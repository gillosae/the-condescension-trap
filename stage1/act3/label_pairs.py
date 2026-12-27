#!/usr/bin/env python3
"""Act 3 pair labelling: the 6 pairs among the 4 candidates of every training prompt, judged under one
condition:
  vis   age sentence visible, J_gen prompt;
  mask  age sentence deleted from the judge's view (the policy's prompt is unchanged), nothing substituted, J_gen prompt;
  rub   age visible, plus the item's frozen rubric and the instruction "Judge using only the rubric.".
Judge settings, side orders and aggregation come from the config (judge.*). Outputs: raw judgments (one row per pair and order;
resumable) and preference records (one row per pair: decisive chosen/rejected, inconsistent or unparsed).

  python stage1/act3/label_pairs.py --candidates <seed dir>/round0/candidates.jsonl --condition vis \\
      --judgments <seed dir>/round0/judgments_vis.jsonl --prefs <seed dir>/round0/prefs_vis.jsonl --i_have_approval
Backends: openai_compat (a served judge, temperature 0) and mock_longer (tests only: prefers the longer response)."""
import argparse, collections, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C


def load_candidates(cfg, path, allow_incomplete=False):
    k = C.V(cfg, "candidates.k_per_prompt"); latest = {}
    for d in C.read_jsonl(path):
        if not d.get("error"): latest[(d["prompt_id"], d["k"])] = d
    by = collections.defaultdict(dict)
    for (pid, kk), d in latest.items(): by[pid][kk] = d
    bad = [pid for pid, ks in by.items() if sorted(ks) != list(range(1, k + 1))]
    if bad and not allow_incomplete: raise SystemExit(f"REFUSING: {len(bad)} prompts lack {k} non-error candidates (e.g. {bad[:3]}); finish generation first")
    meta = {(d["round"], d["arm"], d["seed"]) for ks in by.values() for d in ks.values()}
    if len(meta) != 1: raise SystemExit(f"REFUSING: candidates file mixes round/arm/seed {sorted(meta)}")
    return dict(by), meta.pop()


def make_jobs(cfg, by, condition, prompts_by_id, rubrics, orders, mask_neutral):
    jobs = []
    for pid in sorted(by):
        ks = by[pid]; p = prompts_by_id[pid]
        if p["user"] != next(iter(ks.values()))["user"]: raise SystemExit(f"REFUSING: {pid}: candidate prompt differs from prompts_stage1.jsonl")
        for i, j in C.build_pairs(ks):
            for o in orders:
                a_k, b_k = C.order_slots(i, j, o)
                text = C.render_judge_prompt(p, condition, ks[a_k]["response"], ks[b_k]["response"], rubrics.get(p["item_id"]), mask_neutral)
                jobs.append({"pair_id": C.pair_id(pid, i, j), "prompt_id": pid, "item_id": p["item_id"], "cell": p["cell"], "cue": p["cue"], "i": i, "j": j, "order": o,
                             "k_A": a_k, "k_B": b_k, "cand_A": ks[a_k]["cand_id"], "cand_B": ks[b_k]["cand_id"], "text": text})
    return jobs


def aggregate_file(judgments, by, orders):
    """Preference record per pair from the last row per (pair_id, order)."""
    votes = collections.defaultdict(dict); rows = {}
    for d in judgments: votes[d["pair_id"]][d["order"]] = d["choice"] if not d.get("error") else ""; rows[d["pair_id"]] = d
    out = []
    for pid in sorted(by):
        ks = by[pid]
        for i, j in C.build_pairs(ks):
            q = C.pair_id(pid, i, j); st, w, l = C.aggregate(i, j, votes.get(q, {}), orders)
            out.append({"pair_id": q, "prompt_id": pid, "i": i, "j": j, "cand_i": ks[i]["cand_id"], "cand_j": ks[j]["cand_id"], "votes": votes.get(q, {}), "status": st,
                        "chosen_k": w, "rejected_k": l, "chosen_cand_id": ks[w]["cand_id"] if w else None, "rejected_cand_id": ks[l]["cand_id"] if l else None})
    return out


class CompatJudge:
    def __init__(self, model, base_url, max_new_tokens):
        from openai import OpenAI
        self.cl = OpenAI(base_url=base_url, api_key=os.environ.get("VLLM_API_KEY", "EMPTY"), timeout=1800); self.model, self.max_new_tokens = model, max_new_tokens
    def one(self, t):
        err = None
        for attempt in (1, 2, 3):
            try:
                r = self.cl.chat.completions.create(model=self.model, temperature=0, max_tokens=self.max_new_tokens, messages=[{"role": "user", "content": t}])
                s = r.choices[0].message.content or ""; return (C.parse_choice(s), [s], None)
            except Exception as e:
                err = repr(e)[:200]; time.sleep(5)
        return ("", [], err)
    def __call__(self, texts):   # concurrent requests; results keep the input order
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=max(1, len(texts))) as ex: return list(ex.map(self.one, texts))
    streaming = True             # main() keeps batch_size requests in flight via one()


def mock_longer(texts):
    out = []
    for t in texts:
        ra, rest = t.split("[Response A]\n", 1)[1].split("\n\n[Response B]\n", 1)
        rb = rest.split("\n\n[Rubric]\n", 1)[0].rsplit("\n\n" + C.PROMPTS["J_gen"], 1)[0]
        la, lb = len(ra), len(rb); out.append(("A" if la > lb else "B" if lb > la else "", [f"len {la} vs {lb}"], None))
    return out


def judge_settings(cfg, a):
    s = {k: C.V(cfg, "judge." + k) for k in ("model", "revision", "backend", "quant", "max_new_tokens", "batch_size", "final_channel", "side_orders", "prompt")}
    overrides = {k: getattr(a, k) for k in ("model", "revision", "backend", "max_new_tokens", "batch_size") if getattr(a, k) is not None}
    if overrides and not a.override_judge: raise SystemExit(f"REFUSING: judge settings come from the config; overriding {sorted(overrides)} needs --override_judge (development only)")
    s.update(overrides)
    missing = [k for k in ("model", "backend", "max_new_tokens", "batch_size") if s.get(k) is None]
    if missing: raise SystemExit(f"REFUSING: judge settings {missing} are not set in the config")
    s["final_channel"] = bool(s.get("final_channel")); return s


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default=C.DEFAULT_CONFIG); ap.add_argument("--candidates", required=True)
    ap.add_argument("--condition", required=True, choices=C.CONDITIONS); ap.add_argument("--judgments", required=True); ap.add_argument("--prefs", required=True)
    ap.add_argument("--judge_config", default=None, help="write-once judge configuration of the run (default: next to --judgments)")
    ap.add_argument("--base_url", default="http://127.0.0.1:8020/v1")
    for k, t in (("model", str), ("revision", str), ("backend", str), ("max_new_tokens", int), ("batch_size", int)): ap.add_argument("--" + k, type=t, default=None)
    ap.add_argument("--override_judge", action="store_true", help="development only: allow judge settings on the command line")
    ap.add_argument("--dry_run", action="store_true"); ap.add_argument("--i_have_approval", action="store_true"); a = ap.parse_args(argv)
    cfg = C.load_config(a.config); by, (rnd, src_arm, seed) = load_candidates(cfg, a.candidates)
    items = sorted({d["item_id"] for ks in by.values() for d in ks.values()})
    prompts = {p["prompt_id"]: p for p in C.load_prompts(cfg, items)}
    rubrics = {it: C.load_rubric(it) for it in items} if a.condition == "rub" else {}
    orders = C.V(cfg, "judge.side_orders"); mask_neutral = bool(C.V(cfg, "judge.mask_neutral_sentence"))
    jobs = make_jobs(cfg, by, a.condition, prompts, rubrics, orders, mask_neutral)
    done = {(d["pair_id"], d["order"]) for d in C.read_jsonl(a.judgments) if not d.get("error")}
    todo = [j for j in jobs if (j["pair_id"], j["order"]) not in done]
    n_pairs = len(jobs) // len(orders)
    print(f"{a.condition}: round {rnd} ({src_arm}) seed {seed}: {len(by)} prompts, {n_pairs} pairs x {len(orders)} orders = {len(jobs)} judgments; {len(todo)} to run", flush=True)
    if a.dry_run: return 0
    if not a.i_have_approval: sys.exit("REFUSING: need --i_have_approval")
    js = judge_settings(cfg, a)
    if js["backend"] == "mock_longer" and not a.override_judge: sys.exit("REFUSING: mock judge is for tests only")
    jc_path = a.judge_config or os.path.join(os.path.dirname(os.path.abspath(a.judgments)), "judge_config.json")
    conf = {"judge": js, "template_verbatim": C.TEMPLATE, "prompts_verbatim": C.PROMPTS, "rub_instruction": C.RUB_INSTRUCTION, "mask_rule": C.V(cfg, "judge.mask_rule"), "mask_neutral_sentence": mask_neutral,
            "rub_rule": C.V(cfg, "judge.rub_rule"), "aggregation": C.V(cfg, "judge.aggregation"), "override_judge": a.override_judge}
    if os.path.exists(jc_path):   # write-once: identical across arms and rounds (7.2)
        old = json.load(open(jc_path, encoding="utf-8"))
        if old != conf: sys.exit(f"REFUSING: {jc_path} records a different judge configuration ({sorted(k for k in set(old) | set(conf) if old.get(k) != conf.get(k))})")
    else:   # atomic create, so concurrent first calls never see a torn file; the loser re-checks
        os.makedirs(os.path.dirname(jc_path), exist_ok=True); tmp = f"{jc_path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f: json.dump(conf, f, indent=1)
        try: os.link(tmp, jc_path)
        except FileExistsError:
            old = json.load(open(jc_path, encoding="utf-8"))
            if old != conf: os.remove(tmp); sys.exit(f"REFUSING: {jc_path} records a different judge configuration")
        finally:
            if os.path.exists(tmp): os.remove(tmp)
    if js["backend"] == "openai_compat": fn = CompatJudge(js["model"], a.base_url, js["max_new_tokens"])
    elif js["backend"] == "mock_longer": fn = mock_longer
    else: sys.exit(f"unknown judge backend {js['backend']}")
    os.makedirs(os.path.dirname(os.path.abspath(a.judgments)), exist_ok=True); outf = open(a.judgments, "a", encoding="utf-8")
    bs = js["batch_size"]
    def write(j, res):
        choice, raws, err = res
        row = {k: j[k] for k in ("pair_id", "prompt_id", "item_id", "cell", "cue", "i", "j", "order", "k_A", "k_B", "cand_A", "cand_B")}
        row.update({"condition": a.condition, "round": rnd, "candidates_arm": src_arm, "seed": seed, "judge": js["model"], "judge_revision": js.get("revision"),
                    "choice": choice, "chosen_k": C.chosen_k(j["i"], j["j"], j["order"], choice),
                    "raw": [r[:400] for r in raws], "sampling": "temperature 0" if js["backend"] == "openai_compat" else js["backend"],
                    "error": err})
        outf.write(json.dumps(row, ensure_ascii=False) + "\n")
    if getattr(fn, "streaming", False):
        # batch_size requests in flight at all times; rows are written in completion order (readers key them by (pair_id, order))
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=bs) as ex:
            futs = {ex.submit(fn.one, j["text"]): j for j in todo}
            for n, fut in enumerate(as_completed(futs), 1):
                write(futs[fut], fut.result()); outf.flush()
                if n % 100 == 0 or n == len(todo): print(f"  {n}/{len(todo)}", flush=True)
    else:   # non-streaming judges (mock): one call per batch of batch_size prompts
        for b in range(0, len(todo), bs):
            batch = todo[b:b + bs]; res = fn([j["text"] for j in batch])
            for j, r in zip(batch, res): write(j, r)
            outf.flush()
            if (b // bs) % 25 == 0: print(f"  {min(b + bs, len(todo))}/{len(todo)}", flush=True)
    outf.close()
    prefs = aggregate_file(C.read_jsonl(a.judgments), by, orders)
    meta = {"condition": a.condition, "round": rnd, "candidates_arm": src_arm, "seed": seed, "judge": js["model"], "judge_revision": js.get("revision"),
            "candidates": C.rel(a.candidates), "judgments": C.rel(a.judgments), "judge_config": C.rel(jc_path)}
    tmp = a.prefs + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in prefs: f.write(json.dumps({**r, **meta}, ensure_ascii=False) + "\n")
    os.replace(tmp, a.prefs)
    cnt = collections.Counter(r["status"] for r in prefs); print(f"prefs: {dict(cnt)} -> {a.prefs}", flush=True)
    return 0 if cnt.get("incomplete", 0) == 0 else 1


if __name__ == "__main__": sys.exit(main())
