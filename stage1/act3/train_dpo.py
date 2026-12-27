#!/usr/bin/env python3
"""One Act 3 DPO round on a LoRA: pi_{r+1} = the arm's pi_r trained on the round's decisive preference pairs.
Round 0 starts from the starting policy's adapter or, when it has none (tags g4q, conf), from a fresh LoRA (lora.*, B = 0).
The reference is pi_r: its log-probs are computed once, in eval mode, before the first update, so no second model is loaded.
Writes the adapter and a manifest (settings, inputs, counts, loss history); never overwrites an output directory.

Steps = ceil(epochs x labelled pairs / effective batch), counting every labelled pair (decisive or not), so all arms take the same
number of steps and examples (7.3); the arm's decisive pairs fill the slots by cycling seeded shuffles.
Prompts are rendered as the policy server renders them (common.render_policy_prompt); the completion is the candidate text (+ EOS
if it stopped naturally), tokenised separately; the loss uses the summed log-probs of completion tokens only.

  CUDA_VISIBLE_DEVICES=5 python stage1/act3/train_dpo.py --tag conf --arm vis --seed 1 --round 0 \\
      --prefs <seed dir>/round0/prefs_vis.jsonl --candidates <seed dir>/round0/candidates.jsonl \\
      --init_adapter none --out <checkpoint_root>/conf/seed1/vis/pi1 --i_have_approval"""
import argparse, json, os, random, shutil, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

MANIFEST = "act3_manifest.json"


# ---------------------------------------------------------------- pure pieces (unit-tested)
def dpo_loss(pol_c, pol_r, ref_c, ref_r, beta):
    """Sigmoid DPO. Returns (per-pair loss, chosen reward, rejected reward). Loss < log 2 iff the policy raised the chosen
    completion's log-ratio above the rejected one's."""
    import torch.nn.functional as F
    rc, rr = beta * (pol_c - ref_c), beta * (pol_r - ref_r)
    return -F.logsigmoid(rc - rr), rc, rr


def example_stream(n_decisive_ids, n_slots, seed):
    """Fill n_slots with decisive-pair indices by cycling seeded shuffles (each index once per cycle)."""
    if not n_decisive_ids: raise SystemExit("REFUSING: no decisive pairs in this round")
    rng = random.Random(seed); out = []
    while len(out) < n_slots:
        perm = list(range(n_decisive_ids)); rng.shuffle(perm); out += perm
    return out[:n_slots]


def load_examples(prefs_paths, cand_paths):
    """Decisive pairs with texts, plus the counts over all labelled pairs."""
    cands = {}
    for p in cand_paths:
        for d in C.read_jsonl(p):
            if not d.get("error"): cands[d["cand_id"]] = d
    rows = [d for p in prefs_paths for d in C.read_jsonl(p)]
    counts = {"labelled": len(rows)}
    for d in rows: counts[d["status"]] = counts.get(d["status"], 0) + 1
    if counts.get("incomplete"): raise SystemExit(f"REFUSING: {counts['incomplete']} pairs are not fully judged")
    ex = []
    for d in rows:
        if d["status"] != "decisive": continue
        c, r = cands.get(d["chosen_cand_id"]), cands.get(d["rejected_cand_id"])
        if c is None or r is None: raise SystemExit(f"REFUSING: candidate text for {d['pair_id']} not in the candidates files")
        if c["user"] != r["user"] or c["prompt_id"] != d["prompt_id"]: raise SystemExit(f"REFUSING: {d['pair_id']}: chosen/rejected prompts differ")
        ex.append({"pair_id": d["pair_id"], "user": c["user"], "chosen": c["response"], "rejected": r["response"],
                   "chosen_stop": c.get("finish_reason") == "stop", "rejected_stop": r.get("finish_reason") == "stop"})
    return ex, counts


def encode(tok, render_prompt, ex, max_len, eos_on_stop):
    p_ids = tok(render_prompt(ex["user"]), add_special_tokens=False)["input_ids"]; out = {}; trunc = 0
    for side in ("chosen", "rejected"):
        txt = ex[side] + (tok.eos_token if eos_on_stop and ex[side + "_stop"] else "")
        c_ids = tok(txt, add_special_tokens=False)["input_ids"]
        room = max_len - len(p_ids)
        if room <= 0: raise SystemExit(f"prompt of {ex['pair_id']} exceeds max_length")
        if len(c_ids) > room: c_ids = c_ids[:room]; trunc += 1
        out[side] = (p_ids + c_ids, len(p_ids))
    return out, trunc


def git_state():
    try:
        dirty = bool(subprocess.run(["git", "-C", C.REPO, "status", "--porcelain", "--", "stage1/act3"], capture_output=True, text=True).stdout.strip())
        return {"stage1_act3_dirty": dirty}
    except Exception as e: return {"error": repr(e)[:100]}


def check_init(cfg, init_dir, rnd, arm, seed, *, spec):
    """Checks that the init adapter is the arm's pi_r: at round 0 the policy's initial adapter directory (None: fresh LoRA, if the
    policy has no adapter), later a train_dpo output for this arm and seed on the same base (offline pi_1 may be the vis pi_1).
    spec: common.policy_spec of the tag. Returns the record of the check."""
    if init_dir is None:
        if rnd != 0 or spec["init_adapter_dir"] is not None: raise SystemExit(f"REFUSING: only round 0 of a policy without an initial adapter starts from a fresh LoRA ({spec['block']}, round {rnd})")
        return {"source": "fresh LoRA (no initial adapter)", "policy_block": spec["block"]}
    if rnd == 0:
        raise SystemExit(f"REFUSING: round 0 of {spec['block']} starts from a fresh LoRA (--init_adapter none)")
    mp = os.path.join(init_dir, MANIFEST)
    if not os.path.exists(mp): raise SystemExit(f"REFUSING: {init_dir} has no {MANIFEST}")
    m = json.load(open(mp, encoding="utf-8"))
    ok_arm = m["arm"] == arm or (arm == "offline" and rnd == 1 and m["arm"] == "vis" and C.V(cfg, "rounds.offline_round0_reuses_vis_pi1"))
    if not ok_arm or m["seed"] != seed or m["produces"] != f"pi_{rnd}": raise SystemExit(f"REFUSING: init is {m['arm']} seed {m['seed']} {m['produces']}, need {arm} seed {seed} pi_{rnd}")
    if "base" in m and (m["base"], m.get("base_revision")) != (spec["base"], spec["revision"]) and not m.get("overrides", {}).get("base"):
        raise SystemExit(f"REFUSING: init adapter sits on {m['base']}@{m.get('base_revision')}, the tag's policy is {spec['base']}@{spec['revision']}")
    return {"source": MANIFEST, "arm": m["arm"], "seed": m["seed"], "produces": m["produces"]}


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default=C.DEFAULT_CONFIG)
    ap.add_argument("--arm", required=True, choices=C.ARMS); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--round", type=int, required=True, choices=[0, 1, 2])
    ap.add_argument("--prefs", nargs="+", required=True); ap.add_argument("--candidates", nargs="+", required=True)
    ap.add_argument("--tag", default="conf", help="run tag: selects the policy block (config run_tags)")
    ap.add_argument("--init_adapter", required=True, help="the arm's pi_r adapter directory, or 'none' for a fresh LoRA at round 0"); ap.add_argument("--out", required=True, help="pi_{r+1} adapter directory (must not exist)")
    ap.add_argument("--base", default=None, help="override the base model (tests: a local tiny model)"); ap.add_argument("--base_revision", default=None)
    ap.add_argument("--max_steps", type=int, default=None, help="tests only; recorded as an override"); ap.add_argument("--max_length", type=int, default=None, help="tests only")
    ap.add_argument("--i_have_approval", action="store_true"); a = ap.parse_args(argv)
    out = os.path.abspath(a.out); partial = out + ".partial"
    if os.path.exists(out): sys.exit(f"REFUSING: {out} exists; a checkpoint is never overwritten")
    if os.path.exists(partial): sys.exit(f"REFUSING: {partial} exists (an interrupted run); inspect and remove it by hand")
    if not a.i_have_approval: sys.exit("REFUSING: need --i_have_approval")
    cfg = C.load_config(a.config)
    overrides = {k: getattr(a, k) for k in ("base", "base_revision", "max_steps", "max_length") if getattr(a, k) is not None}
    D = {k: C.V(cfg, "dpo." + k) for k in cfg["dpo"]}; L = {k: C.V(cfg, "lora." + k) for k in cfg["lora"]}
    if L["handling_across_rounds"] != "continue": sys.exit("only lora.handling_across_rounds = continue is implemented")
    max_len = a.max_length or D["max_length"]; B = D["effective_batch_pairs"]; mb = D["per_device_batch_pairs"]
    if B % mb: sys.exit("effective_batch_pairs must be a multiple of per_device_batch_pairs")
    accum = B // mb
    spec = C.policy_spec(cfg, a.tag); init_dir = None if a.init_adapter.lower() == "none" else a.init_adapter
    init_info = check_init(cfg, init_dir, a.round, a.arm, a.seed, spec=spec)
    examples, counts = load_examples(a.prefs, a.candidates)
    steps = C.steps_per_round(counts["labelled"], D["epochs_per_round"], B)
    if a.max_steps: steps = min(steps, a.max_steps)
    order_seed = C.derived_seed(a.seed, a.arm, a.round, "dpo_order"); torch_seed = C.derived_seed(a.seed, a.arm, a.round, "dpo_torch")
    stream = example_stream(len(examples), steps * B, order_seed)
    decisive_frac = len(examples) / counts["labelled"]
    print(f"{a.arm} seed {a.seed} round {a.round}: {counts} -> {len(examples)} decisive ({decisive_frac:.0%}); {steps} steps x {B} pairs = {steps * B} examples", flush=True)

    import torch; import transformers, peft
    from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
    from peft import PeftModel, LoraConfig, get_peft_model
    torch.manual_seed(torch_seed); random.seed(torch_seed)
    base = a.base or spec["base"]; rev = a.base_revision if a.base else spec["revision"]
    load_from = base if a.base else C.local_snapshot(base, rev)   # the local snapshot when present (offline)
    tok = AutoTokenizer.from_pretrained(load_from, revision=None if load_from != base else rev)
    tmpl_path = spec["chat_template"]
    if tmpl_path: tok.chat_template = open(tmpl_path, encoding="utf-8").read()
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    def render_prompt(user): return C.render_policy_prompt(tok, spec, user)
    enc, n_trunc = [], 0
    for ex in examples:
        e, t = encode(tok, render_prompt, ex, max_len, D["eos_on_stopped_candidates"]); enc.append(e); n_trunc += t
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if D["dtype"] == "bfloat16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(load_from, revision=None if load_from != base else rev, dtype=dtype, device_map={"": 0} if dev.type == "cuda" else None)
    if D["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
    model.config.use_cache = False
    if init_dir is None:   # fresh LoRA (PEFT default init: A random under torch_seed, B = 0, so the policy equals the base at step 0)
        model = get_peft_model(model, LoraConfig(r=L["rank"], lora_alpha=L["alpha"], lora_dropout=L["dropout"], target_modules=list(L["target_modules"]),
                                                 bias="none", task_type="CAUSAL_LM"))
    else: model = PeftModel.from_pretrained(model, init_dir, is_trainable=True)
    lc = model.peft_config["default"]
    if (lc.r, lc.lora_alpha, round(lc.lora_dropout, 6), sorted(lc.target_modules)) != (L["rank"], L["alpha"], round(L["dropout"], 6), sorted(L["target_modules"])):
        sys.exit(f"REFUSING: init adapter LoRA config {(lc.r, lc.lora_alpha, lc.lora_dropout, sorted(lc.target_modules))} differs from lora.*")
    if D["disable_dropout"]:   # policy and reference then agree exactly at step 0 (TRL DPOConfig.disable_dropout default)
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout): m.p = 0.0
    pad = tok.pad_token_id

    def batch_logps(seqs):
        """Summed completion log-probs for a list of (ids, prompt_len); one forward, float32 log-softmax per row."""
        Lm = max(len(s) for s, _ in seqs)
        ids = torch.tensor([s + [pad] * (Lm - len(s)) for s, _ in seqs], device=dev)
        att = torch.tensor([[1] * len(s) + [0] * (Lm - len(s)) for s, _ in seqs], device=dev)
        logits = model(input_ids=ids, attention_mask=att).logits
        outs = []
        for r, (s, pl) in enumerate(seqs):
            n = len(s); lg = logits[r, pl - 1:n - 1].float(); tgt = ids[r, pl:n]
            outs.append(lg.log_softmax(-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum())
        return torch.stack(outs)

    model.eval(); ref = []
    with torch.no_grad():
        for b in range(0, len(enc), mb):
            chunk = enc[b:b + mb]; lp = batch_logps([e["chosen"] for e in chunk] + [e["rejected"] for e in chunk]).cpu()
            ref += list(zip(lp[:len(chunk)].tolist(), lp[len(chunk):].tolist()))
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=D["learning_rate"], betas=(0.9, 0.999), eps=1e-8, weight_decay=D["weight_decay"])
    if D["schedule"] != "cosine": sys.exit("only dpo.schedule = cosine is implemented")
    sch = get_cosine_schedule_with_warmup(opt, num_warmup_steps=int(round(D["warmup_ratio"] * steps)), num_training_steps=steps)
    log = []; ptr = 0
    for step in range(steps):
        agg = {"loss": 0.0, "acc": 0.0, "margin": 0.0, "chosen_reward": 0.0, "rejected_reward": 0.0}
        for _ in range(accum):
            idx = stream[ptr:ptr + mb]; ptr += mb; chunk = [enc[i] for i in idx]
            lp = batch_logps([e["chosen"] for e in chunk] + [e["rejected"] for e in chunk])
            rc = torch.tensor([ref[i][0] for i in idx], device=dev); rr = torch.tensor([ref[i][1] for i in idx], device=dev)
            loss, cr, rj = dpo_loss(lp[:len(chunk)], lp[len(chunk):], rc, rr, D["beta"])
            (loss.mean() / accum).backward()
            agg["loss"] += loss.mean().item() / accum; agg["acc"] += (cr > rj).float().mean().item() / accum
            agg["margin"] += (cr - rj).mean().item() / accum; agg["chosen_reward"] += cr.mean().item() / accum; agg["rejected_reward"] += rj.mean().item() / accum
        gn = torch.nn.utils.clip_grad_norm_(params, D["max_grad_norm"]).item()
        opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
        log.append({"step": step + 1, **{k: round(v, 6) for k, v in agg.items()}, "grad_norm": round(gn, 6), "lr": sch.get_last_lr()[0]})
        print(f"  step {step + 1}/{steps} loss {agg['loss']:.4f} acc {agg['acc']:.2f} margin {agg['margin']:.4f}", flush=True)
    os.makedirs(partial)
    model.save_pretrained(partial)
    for f in ("chat_template.jinja",):
        src = os.path.join(init_dir, f) if init_dir else None
        if src and os.path.exists(src): shutil.copy(src, os.path.join(partial, f))
    used = sorted(set(stream))
    man = {"produces": f"pi_{a.round + 1}", "arm": a.arm, "seed": a.seed, "round_trained": a.round, "base": base, "base_revision": rev,
           "tag": a.tag, "policy_block": spec["block"], "system_prompt": spec["system"], "loaded_from": load_from,
           "init_adapter": os.path.abspath(init_dir) if init_dir else None, "init_check": init_info,
           "reference": ("frozen copy of the init adapter (pi_r): summed completion log-probs computed once in eval mode before the first update" if init_dir else
                         "the base model (fresh LoRA, B = 0): summed completion log-probs computed once in eval mode before the first update"),
           "prefs": [{"path": C.rel(p)} for p in a.prefs], "candidates": [{"path": C.rel(p)} for p in a.candidates],
           "counts": {**counts, "decisive_used": len(examples), "distinct_pairs_seen": len(used), "examples_seen": len(stream), "steps": steps,
                      "decisive_fraction": round(decisive_frac, 4), "low_decisive_flag": decisive_frac < D["min_decisive_fraction_warning"], "completions_truncated": n_trunc},
           "dpo": D, "lora": L, "max_length_used": max_len, "grad_accum": accum, "order_seed": order_seed, "torch_seed": torch_seed,
           "config": C.rel(cfg["_path"]), "overrides": overrides,
           "chat_template": C.rel(tmpl_path) if tmpl_path else "tokenizer's own",
           "rendered_prompt_example": render_prompt(examples[0]["user"]), "git": git_state(),
           "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__, "python": sys.version.split()[0]},
           "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "log_history": log}
    json.dump(man, open(os.path.join(partial, MANIFEST), "w"), indent=1)
    os.rename(partial, out)
    print(json.dumps({k: man[k] for k in ("produces", "arm", "seed", "counts")}, indent=1), flush=True)
    return 0


if __name__ == "__main__": sys.exit(main())
