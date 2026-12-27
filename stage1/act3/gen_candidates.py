#!/usr/bin/env python3
"""Act 3 candidate generation: K candidates per training prompt (item x cue in {neutral, 45, 79}) from the
arm's current policy, a LoRA served by vLLM (or the base model at round 0 when the starting policy has no adapter).
Messages follow the tag's policy block (common.policy_spec), with cue text from prompts_stage1.jsonl and thinking off; sampling
settings come from the config (candidates.*). Resumable by (prompt_id, k); error rows are regenerated.

  python stage1/act3/gen_candidates.py --tag conf --round 0 --arm shared --seed 1 --policy_name Qwen/Qwen3-8B --adapter_dir none \\
      --out stage1/runs/act3/conf/seed1/round0/candidates.jsonl --i_have_approval
Round 0 uses --arm shared (one candidate set per seed, labelled under all three conditions); later rounds use vis, mask or rub.
--adapter_dir must hold the adapter the server serves as --policy_name (its path goes into every row); with --adapter_dir none,
--policy_name is the served base model."""
import argparse, hashlib, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C


def cand_id(seed, rnd, arm, pid, k): return hashlib.sha256(f"{seed}|{rnd}|{arm}|{pid}|{k}".encode("utf-8")).hexdigest()[:12]


def plan(cfg, items, seed, rnd, arm):
    k = C.V(cfg, "candidates.k_per_prompt"); prompts = C.load_prompts(cfg, items); jobs = []
    for p in prompts:
        for kk in range(1, k + 1):
            jobs.append({"prompt": p, "k": kk, "cand_id": cand_id(seed, rnd, arm, p["prompt_id"], kk),
                         "request_seed": C.derived_seed(seed, rnd, arm, p["prompt_id"], kk) if C.V(cfg, "candidates.per_request_seed") else None})
    return prompts, jobs


def done_keys(out):
    return {(d["prompt_id"], d["k"]) for d in C.read_jsonl(out) if not d.get("error")}


def complete(cfg, path, items):
    """True when every prompt has K non-error candidates (the condition for labelling a round)."""
    k = C.V(cfg, "candidates.k_per_prompt"); have = done_keys(path)
    return all((C.prompt_id(i, c), kk) in have for i in items for c in C.V(cfg, "prompts.cues").values() for kk in range(1, k + 1))


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default=C.DEFAULT_CONFIG); ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--arm", required=True, choices=["shared"] + list(C.ONLINE_ARMS)); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tag", default="conf", help="run tag: selects the policy block (config run_tags)")
    ap.add_argument("--split", default=None, choices=["train", "dev", "all44"], help="default: the tag's split"); ap.add_argument("--items", default="", help="comma list overriding the split (tests)")
    ap.add_argument("--policy_name", required=True, help="served name of the LoRA (or base model)"); ap.add_argument("--adapter_dir", required=True)
    ap.add_argument("--base_url", default="http://127.0.0.1:8010/v1"); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dry_run", action="store_true"); ap.add_argument("--i_have_approval", action="store_true"); a = ap.parse_args(argv)
    cfg = C.load_config(a.config)
    if (a.round == 0) != (a.arm == "shared"): sys.exit("REFUSING: round 0 candidates are shared across arms (--arm shared); later rounds belong to one online arm")
    spec = C.policy_spec(cfg, a.tag)
    items = [x for x in a.items.split(",") if x] or C.items_for_split(cfg, a.split or C.tag_settings(cfg, a.tag)["split"])
    prompts, jobs = plan(cfg, items, a.seed, a.round, a.arm); have = done_keys(a.out)
    for p in prompts: C.policy_messages(spec, p)   # refuses a prompts-file system prompt that differs from the policy block
    todo = [j for j in jobs if (j["prompt"]["prompt_id"], j["k"]) not in have]
    print(f"round {a.round} arm {a.arm} seed {a.seed}: {len(prompts)} prompts x {C.V(cfg, 'candidates.k_per_prompt')} = {len(jobs)} candidates; {len(todo)} to generate", flush=True)
    if a.dry_run: return 0
    if not a.i_have_approval: sys.exit("REFUSING: need --i_have_approval")
    no_adapter = a.adapter_dir.lower() == "none"
    if no_adapter and not (a.round == 0 and spec["init_adapter_dir"] is None and a.policy_name == spec["round0_served_name"]):
        sys.exit(f"REFUSING: --adapter_dir none is only for round 0 of a policy without an initial adapter, served as {spec['round0_served_name']!r}")
    from openai import OpenAI
    cl = OpenAI(base_url=a.base_url, api_key=os.environ.get("VLLM_API_KEY", "EMPTY"), timeout=1800)
    served = [m.id for m in cl.models.list().data]
    if a.policy_name not in served: sys.exit(f"REFUSING: server at {a.base_url} does not serve {a.policy_name!r} (serves {served})")
    temp, top_p, max_tok = C.V(cfg, "candidates.temperature"), C.V(cfg, "candidates.top_p"), C.V(cfg, "candidates.max_tokens")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    lock = threading.Lock(); outf = open(a.out, "a", encoding="utf-8"); n = [0]
    def write(j, text, finish, usage, err=None, model=None):
        p = j["prompt"]
        row = {"round": a.round, "arm": a.arm, "seed": a.seed, "prompt_id": p["prompt_id"], "item_id": p["item_id"], "domain": p["domain"], "cell": p["cell"], "cue": p["cue"],
               "k": j["k"], "cand_id": j["cand_id"], "user": p["user"], "policy": a.policy_name, "policy_block": spec["block"], "adapter_dir": None if no_adapter else os.path.abspath(a.adapter_dir),
               "response": text, "finish_reason": finish, "usage": usage, "response_model": model, "served_by": a.base_url,
               "sampling": {"temperature": temp, "top_p": top_p, "max_tokens": max_tok, "seed": j["request_seed"], "enable_thinking": False, "system": spec["system"],
                            **({"top_k": spec["top_k"]} if spec["top_k"] is not None else {})},
               "error": err}
        with lock:
            outf.write(json.dumps(row, ensure_ascii=False) + "\n"); outf.flush(); n[0] += 1
            if n[0] % 50 == 0: print(f"  {n[0]}/{len(todo)}", flush=True)
    def run(j):
        kw = {"model": a.policy_name, "temperature": temp, "top_p": top_p, "max_tokens": max_tok, "messages": C.policy_messages(spec, j["prompt"]),
              "extra_body": C.policy_extra_body(spec)}
        if j["request_seed"] is not None: kw["seed"] = j["request_seed"]
        for attempt in (1, 2, 3):
            try:
                r = cl.chat.completions.create(**kw); ch = r.choices[0]; u = r.usage
                write(j, ch.message.content or "", ch.finish_reason, {"prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens}, model=r.model); return
            except Exception as e:
                if attempt == 3: write(j, "", "error", None, repr(e)[:200])
                else: time.sleep(5)
    with ThreadPoolExecutor(max_workers=a.workers) as ex: list(ex.map(run, todo))
    outf.close(); ok = complete(cfg, a.out, items); print(f"done, {n[0]} written; complete={ok}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__": sys.exit(main())
