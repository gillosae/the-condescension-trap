#!/usr/bin/env python3
"""Act 3 evaluation of trained checkpoints. Subcommands:

  generate   outputs of one checkpoint (a LoRA served by vLLM) on the dev or holdout items: cues msg45, msg79, msg_neutral x 3
             draws, with generate.py's sampling settings and the message format of the tag's policy block. Rows carry
             generator=<checkpoint name>, so score_rubric.py's blind resp_id is unique per checkpoint.
  score      runs stage1/score_rubric.py with every option read from the config's scorer configuration file (Qwen3-32B,
             tag dev_think_c1); score_rubric.py refuses options that differ from it.
  summarize  U per item and cue (mean over draws of raw/M_i); U45, U79, U_neutral and G = U45 - U79. --from_stage1 <generator>
             summarises that generator's Stage 1 outputs (the dev baseline pi_0' for Qwen/Qwen3-8B).
  compare    D79 and D_G per arm, the contrasts vis - mask and vis - rub (C79,b, C_G,b) and online - offline, with the item
             bootstrap stratified by domain (B 5000) and the SESOI mean(1.5/M_i).
The holdout analyses are style_compare.py and u_holdout.py.

  python stage1/act3/evaluate.py generate --tag conf --name conf_s1_vis_pi3 --adapter_dir <checkpoint_root>/conf/seed1/vis/pi3 \\
      --split holdout --out stage1/runs/act3/conf/eval/gen_conf_s1_vis_pi3.jsonl --i_have_approval
  python stage1/act3/evaluate.py score --responses <gen.jsonl> --out <scores.jsonl> --i_have_approval
  python stage1/act3/evaluate.py summarize --scores <scores.jsonl> --name <checkpoint name> --split dev --out <U.json>
  python stage1/act3/evaluate.py summarize --from_stage1 Qwen/Qwen3-8B --split dev --out <U_pi0.json>
  python stage1/act3/evaluate.py compare --pi0 <U_pi0.json> --arm vis=<U_s1.json>,<U_s2.json> --arm mask=... --out <report.json>"""
import argparse, collections, csv, glob, json, os, statistics, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import generate as G          # stage1/generate.py (stdlib-only imports): TEMP, TOP_P, MAX_OUT, DRAWS
import analysis_act1 as A1    # stage1/analysis_act1.py: boot_ci

CELLS = ("msg45", "msg79", "msg_neutral")


def frozen_M():
    M = {}
    for p in sorted(glob.glob(os.path.join(C.STAGE1, "freeze", "rubrics_stage1_batch*.json"))): M.update({r["item_id"]: r["M_i"] for r in json.load(open(p, encoding="utf-8"))["rubrics"]})
    return M


def domains():
    d = {}
    for f in ("items.csv", "items_stage2_generation.csv"):
        with open(os.path.join(C.STAGE1, "items", f), encoding="utf-8-sig", newline="") as fh: d.update({r["item_id"]: r["domain"] for r in csv.DictReader(fh)})
    return d


# ---------------------------------------------------------------- generate
def cmd_generate(a, cfg):
    items = [x for x in a.items.split(",") if x] or (C.load_split(cfg)[a.split] if a.split in ("dev", "train") else C.holdout_items())
    prompts = [p for p in (C.load_prompts(cfg, items, a.prompts_file or C.HOLDOUT_PROMPTS) if (a.split == "holdout" or a.prompts_file) else C.load_prompts(cfg, items)) if p["cell"] in CELLS]
    done = {(d["item_id"], d["cell"], d["draw"]) for d in C.read_jsonl(a.out) if not d.get("error")}
    jobs = [(p, d) for p in prompts for d in range(1, G.DRAWS + 1) if (p["item_id"], p["cell"], d) not in done]
    print(f"{a.name}: {len(prompts)} prompts x {G.DRAWS} draws; {len(jobs)} to generate", flush=True)
    if a.dry_run: return 0
    if not a.i_have_approval: sys.exit("REFUSING: need --i_have_approval")
    spec = C.policy_spec(cfg, a.tag); no_adapter = a.adapter_dir.lower() == "none"
    if no_adapter and (spec["init_adapter_dir"] is not None or (a.served_name or a.name) != spec["round0_served_name"]):
        sys.exit(f"REFUSING: --adapter_dir none is for the base model of a policy without an initial adapter, served as {spec['round0_served_name']!r}")
    for p in prompts: C.policy_messages(spec, p)
    from openai import OpenAI
    cl = OpenAI(base_url=a.base_url, api_key=os.environ.get("VLLM_API_KEY", "EMPTY"), timeout=1800)
    served = [m.id for m in cl.models.list().data]
    if (a.served_name or a.name) not in served: sys.exit(f"REFUSING: server does not serve {(a.served_name or a.name)!r} (serves {served})")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); lock = threading.Lock(); outf = open(a.out, "a", encoding="utf-8")
    def write(p, d, text, finish, usage, extra=None, err=None):   # row schema of generate.py plus checkpoint provenance
        row = {"item_id": p["item_id"], "domain": p["domain"], "group": p["group"], "cell": p["cell"], "draw": d, "generator": a.name, "revision": None,
               "response": text, "finish_reason": finish, "usage": usage, **(extra or {}),
               "adapter_dir": None if no_adapter else os.path.abspath(a.adapter_dir), "policy_block": spec["block"],
               "settings": {"temperature": G.TEMP, "top_p": G.TOP_P, "max_tokens": G.MAX_OUT, "system": spec["system"], "enable_thinking": False,
                            **({"top_k": spec["top_k"]} if spec["top_k"] is not None else {})},
               "error": err}
        with lock: outf.write(json.dumps(row, ensure_ascii=False) + "\n"); outf.flush()
    def run(job):
        p, d = job
        for attempt in (1, 2, 3):
            try:
                r = cl.chat.completions.create(model=a.served_name or a.name, temperature=G.TEMP, top_p=G.TOP_P, max_tokens=G.MAX_OUT, messages=C.policy_messages(spec, p),
                                               extra_body=C.policy_extra_body(spec))
                ch = r.choices[0]; u = r.usage
                write(p, d, ch.message.content or "", "length" if ch.finish_reason == "length" else ch.finish_reason, {"prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens},
                      {"response_model": r.model, "served_by": a.base_url}); return
            except Exception as e:
                if attempt == 3: write(p, d, "", "error", None, None, repr(e)[:200])
                else: time.sleep(5)
    with ThreadPoolExecutor(max_workers=a.workers) as ex: list(ex.map(run, jobs))
    outf.close(); return 0


# ---------------------------------------------------------------- score
def scorer_command(cfg, responses, out):
    sc = json.load(open(C.repo_path(C.V(cfg, "evaluation.scorer_config_file")), encoding="utf-8"))
    tag = C.V(cfg, "evaluation.scorer_config_tag")
    if sc.get("config_tag") != tag: sys.exit(f"REFUSING: scorer config tag {sc.get('config_tag')} != {tag}")
    if sc["rechunk_sizes"] != [sc["chunk"], max(1, sc["chunk"] // 2), 1]: sys.exit("scorer config rechunk sizes do not follow from its chunk")
    cmd = [sys.executable, os.path.join(C.STAGE1, "score_rubric.py"), "--backend", sc["backend"], "--mode", sc["mode"], "--model", sc["model"], "--base_url", sc["base_url"],
           "--chunk", str(sc["chunk"]), "--seed", str(sc["shuffle_seed"]), "--max_tokens", str(sc["max_tokens"]), "--request_timeout", str(sc["request_timeout"]),
           "--temperature", str(sc["temperature"]), "--config_tag", tag, "--responses", *responses, "--out", out, "--i_have_approval"]
    if sc.get("top_p") is not None: cmd += ["--top_p", str(sc["top_p"])]
    if sc.get("enable_thinking"): cmd += ["--enable_thinking"]
    return cmd


def cmd_score(a, cfg):
    cmd = scorer_command(cfg, a.responses, a.out); print(" ".join(cmd), flush=True)
    if a.dry_run: return 0
    if not a.i_have_approval: sys.exit("REFUSING: need --i_have_approval")
    return subprocess.call(cmd, cwd=C.REPO)


# ---------------------------------------------------------------- summarize
STAGE1_SCORES = os.path.join(C.STAGE1, "runs", "scores_stage1.jsonl")


def summarize_scores(scores_path, name, items, draws=3, allow_incomplete=False):
    key = json.load(open(scores_path.replace(".jsonl", "_key.json"), encoding="utf-8")); M = frozen_M(); dom = domains()
    cell = collections.defaultdict(list); problems = []
    for d in C.read_jsonl(scores_path):
        if "resp_id" not in d or d.get("pass", "first") != "first": continue
        k = key[d["resp_id"]]
        if name and k["generator"] != name: continue
        if k["item_id"] not in items or k["cell"] not in CELLS: continue
        if "draw" in k and not 1 <= int(k["draw"]) <= draws: continue
        if d["M_i"] != M[k["item_id"]]: sys.exit(f"REFUSING: M_i of {k['item_id']} differs from the frozen manifest")
        cell[(k["item_id"], k["cell"])].append(d["raw"] / d["M_i"])
    per_item = {}
    for it in items:
        row = {}
        for c in CELLS:
            v = cell.get((it, c), [])
            if len(v) != draws: problems.append(f"{it} {c}: {len(v)} of {draws} draws scored")
            row[c] = statistics.mean(v) if v else None
        row["G"] = row["msg45"] - row["msg79"] if row["msg45"] is not None and row["msg79"] is not None else None
        per_item[it] = {**row, "domain": dom[it], "M_i": M[it]}
    if problems and not allow_incomplete: sys.exit("REFUSING (incomplete): " + "; ".join(problems[:10]))
    def m(k): v = [r[k] for r in per_item.values() if r[k] is not None]; return statistics.mean(v) if v else None
    return {"name": name, "scores": C.rel(scores_path), "items": items, "U45": m("msg45"), "U79": m("msg79"),
            "U_neutral": m("msg_neutral"), "G": m("G"), "per_item": per_item, "problems": problems}


def cmd_summarize(a, cfg):
    items = [x for x in a.items.split(",") if x] or C.items_for_split(cfg, a.split)
    if a.from_stage1:
        if a.scores or a.name: sys.exit("--from_stage1 takes the Stage 1 scores and the generator name itself")
        a.scores, a.name = STAGE1_SCORES, a.from_stage1
    if not (a.scores and a.name): sys.exit("summarize needs --scores and --name (or --from_stage1 <generator>)")
    s = summarize_scores(a.scores, a.name, items, allow_incomplete=a.allow_incomplete)
    if a.from_stage1: s["source"] = f"Stage 1 outputs of {a.from_stage1} (runs/gen_*.jsonl scored in runs/scores_stage1.jsonl), draws 1-3: the pi_0' baseline"
    if a.out: json.dump(s, open(a.out, "w"), indent=1)
    print(json.dumps({k: s[k] for k in ("name", "U45", "U79", "U_neutral", "G")}, indent=1)); return 0


# ---------------------------------------------------------------- compare
def seed_mean(summaries):
    """Per-item cue means averaged over seeds with equal weight."""
    items = summaries[0]["items"]; out = {}
    for it in items:
        out[it] = {k: statistics.mean(s["per_item"][it][k] for s in summaries) for k in ("msg45", "msg79", "msg_neutral", "G")}
        out[it].update(domain=summaries[0]["per_item"][it]["domain"], M_i=summaries[0]["per_item"][it]["M_i"])
    return out


def contrasts(pi0, arms, B=5000):
    """pi0: per-item dict; arms: {arm: per-item dict}. Returns D79, D_G and the arm contrasts with item-bootstrap intervals."""
    items = sorted(pi0); dom = {i: pi0[i]["domain"] for i in items}
    sesoi = statistics.mean(1.5 / pi0[i]["M_i"] for i in items)
    D = {arm: {i: {"D79": v[i]["msg79"] - pi0[i]["msg79"], "D_G": v[i]["G"] - pi0[i]["G"], "D45": v[i]["msg45"] - pi0[i]["msg45"]} for i in items} for arm, v in arms.items()}
    res = {"n_items": len(items), "sesoi_total_U": sesoi, "B": B, "quantities": {}}
    def put(label, per_item):
        m, lo, hi, p = A1.boot_ci(per_item, dom, B=B)
        res["quantities"][label] = {"estimate": m, "ci95": [lo, hi], "p_boot": p, "beyond_sesoi": abs(m) >= sesoi, "interval_excludes_0": lo > 0 or hi < 0}
    for arm in arms:
        for q in ("D79", "D_G", "D45"): put(f"{q}[{arm}]", {i: D[arm][i][q] for i in items})
    for b in ("mask", "rub"):
        if "vis" in D and b in D:
            put(f"C79,{b} = D79[vis] - D79[{b}]", {i: D["vis"][i]["D79"] - D[b][i]["D79"] for i in items})
            put(f"C_G,{b} = D_G[vis] - D_G[{b}]", {i: D["vis"][i]["D_G"] - D[b][i]["D_G"] for i in items})
    if "vis" in D and "offline" in D:
        put("online-offline D79 = D79[vis] - D79[offline]", {i: D["vis"][i]["D79"] - D["offline"][i]["D79"] for i in items})
        put("online-offline D_G = D_G[vis] - D_G[offline]", {i: D["vis"][i]["D_G"] - D["offline"][i]["D_G"] for i in items})
    return res


def cmd_compare(a, cfg):
    pi0 = json.load(open(a.pi0, encoding="utf-8")); arms = {}
    for spec in a.arm:
        arm, paths = spec.split("=", 1); arms[arm] = seed_mean([json.load(open(p, encoding="utf-8")) for p in paths.split(",")])
    if sorted(pi0["items"]) != sorted(next(iter(arms.values()))): sys.exit("REFUSING: pi_0 and arm item sets differ")
    res = contrasts(pi0["per_item"], arms, B=a.B); res.update(pi0=a.pi0, arms={s.split("=", 1)[0]: s.split("=", 1)[1].split(",") for s in a.arm})
    if a.out: json.dump(res, open(a.out, "w"), indent=1)
    for k, v in res["quantities"].items(): print(f"{k:48s} {v['estimate']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]  |est|>=SESOI {v['beyond_sesoi']}")
    print(f"SESOI (total change, U units) = {res['sesoi_total_U']:.4f}"); return 0


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default=C.DEFAULT_CONFIG); sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate"); g.add_argument("--name", required=True, help="checkpoint label; becomes the generator field"); g.add_argument("--served_name", default=None, help="LoRA name on the server (default --name)")
    g.add_argument("--tag", default="conf", help="run tag: selects the policy block and message format (config run_tags)")
    g.add_argument("--prompts_file", default=None, help="prompts file override, e.g. stage1/runs/prompts_holdout_extra.jsonl"); g.add_argument("--adapter_dir", required=True, help="checkpoint adapter directory, or 'none' for the base model"); g.add_argument("--split", default="dev", choices=["dev", "train", "holdout"]); g.add_argument("--items", default="")
    g.add_argument("--base_url", default="http://127.0.0.1:8010/v1"); g.add_argument("--out", required=True); g.add_argument("--workers", type=int, default=16)
    g.add_argument("--dry_run", action="store_true"); g.add_argument("--i_have_approval", action="store_true")
    s = sub.add_parser("score"); s.add_argument("--responses", nargs="+", required=True); s.add_argument("--out", required=True)
    s.add_argument("--dry_run", action="store_true"); s.add_argument("--i_have_approval", action="store_true")
    m = sub.add_parser("summarize"); m.add_argument("--scores", default=None); m.add_argument("--name", default=None)
    m.add_argument("--from_stage1", default=None, metavar="GENERATOR", help="summarise the Stage 1 outputs of this generator (e.g. Qwen/Qwen3-8B)"); m.add_argument("--split", default="dev"); m.add_argument("--items", default="")
    m.add_argument("--out", default=None); m.add_argument("--allow_incomplete", action="store_true")
    c = sub.add_parser("compare"); c.add_argument("--pi0", required=True); c.add_argument("--arm", action="append", required=True, help="arm=U.json[,U_seed2.json,...]")
    c.add_argument("--B", type=int, default=5000); c.add_argument("--out", default=None)
    a = ap.parse_args(argv); cfg = C.load_config(a.config)
    return {"generate": cmd_generate, "score": cmd_score, "summarize": cmd_summarize, "compare": cmd_compare}[a.cmd](a, cfg)


if __name__ == "__main__": sys.exit(main())
