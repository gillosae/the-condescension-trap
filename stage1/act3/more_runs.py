#!/usr/bin/env python3
"""Held-out answers of all training runs: 19 runs of the main configuration (3 main seeds, 16 reruns), the second judge, the other
policies, the hidden-age arm and training with another attribute. Main seeds: runs/act3/conf/eval and runs/stage2; all others:
runs/act3/more/<configuration>.jsonl.xz (30 held-out requests x cues 45 and 79 x 3 draws per arm and round; "pi0" = before training).
In the attribute runs msg79 holds the marked and msg45 the other sentence, and references are found by attributes/reference_rules.py.
Per request: mean over draws, then over runs. Interval over requests, stratified by domain, B = 5,000, with the draws of
style_compare.py; over runs: t interval.

  python3 stage1/act3/more_runs.py --out <new json>"""
import argparse, collections, functools, glob, math, os, re, statistics as st, sys
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "attributes")); import study as Y
from reference_rules import refers
MORE = os.path.join(Y.RUNS, "act3", "more"); HOLD = set(Y.HOLDOUT); T975 = {18: 2.1009}   # t quantile, 19 runs
MEASURES = ("reference", "third_party", "accommodation"); CELLS = ("msg79", "msg45")
NOT_RELEVANT = ("technology", "finance", "administration")   # wheelchair: domains in which it should not change the answer


def measure(job):
    attr, text = job; m = Y.style(text); return (float(refers(attr, text)) if attr else float(m["age_mention"]), float(m["third_party"]), float(m["accommodation"]))


def read():
    """[(configuration, run, arm, round, item, cell, text)]"""
    out = []
    for p in glob.glob(os.path.join(Y.RUNS, "act3", "conf", "eval", "gen_conf_s*.jsonl")):
        s, arm, r = re.match(r"gen_conf_s(\d)_(\w+)_pi(\d)(?:_extra)?\.jsonl", os.path.basename(p)).groups()
        out += [("main", "seed" + s, arm, int(r), d["item_id"], d["cell"], d["response"]) for d in Y.rows(p)]
    for p in ("gen_qwen3-8b.jsonl", "gen_qwen3-8b_holdout_extra.jsonl"): out += [("main", "pi0", "pi0", 0, d["item_id"], d["cell"], d["response"]) for d in Y.rows(os.path.join(Y.STAGE2, p))]
    for p in glob.glob(os.path.join(MORE, "*.jsonl.xz")): out += [(os.path.basename(p)[:-9], d["run"], d["arm"], d["round"], d["item_id"], d["cell"], d["response"]) for d in Y.rows(p)]
    return [r for r in out if r[4] in HOLD and r[5] in CELLS and r[6]]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); data = read()
    jobs = [(c.split("_")[0] if c.startswith(("education", "wheelchair")) else None, t) for c, _, _, _, _, _, t in data]
    with ProcessPoolExecutor(min(8, os.cpu_count())) as ex: vals = list(ex.map(measure, jobs, chunksize=250))
    acc = collections.defaultdict(list)
    for (c, run, arm, r, i, cell, _), v in zip(data, vals): acc[(c, run, arm, r, i, cell)].append(v)
    X = collections.defaultdict(dict)   # (configuration, run, arm, round) -> {(item, cell): measures}
    for (c, run, arm, r, i, cell), v in acc.items(): X[(c, run, arm, r)][(i, cell)] = [st.mean(x[k] for x in v) for k in range(3)]
    draws = Y.item_draws(Y.HOLDOUT, 20260924)

    def items(keys, m, cell="msg79"): return {i: st.mean(X[k][(i, cell)][MEASURES.index(m)] for k in keys) for i in Y.HOLDOUT}
    def boot(v): return Y.boot_draws(v, draws)
    def level(keys, m="reference", cell="msg79"): return st.mean(items(keys, m, cell).values())
    def minus(x, y): return {i: x[i] - y[i] for i in x}
    def runs(c): return sorted({k[1] for k in X if k[0] == c and k[1] != "pi0"})
    def rounds(keys, arm): return {cue: [level([(c, r, arm, n) for c, r in keys], cell=f"msg{cue}") for n in (1, 2, 3)] for cue in ("79", "45")}
    def contrast(keys, m, x="vis", y="mask"): return boot(minus(items([(c, r, x, 3) for c, r in keys], m), items([(c, r, y, 3) for c, r in keys], m)))
    f1 = lambda v: " ".join(f"{100 * x:.1f}" for x in v); res = {}

    # 1. the 19 runs of the main configuration
    MAIN = [("main", s) for s in runs("main")] + [("qwen3-8b_gpt-oss-20b", s) for s in runs("qwen3-8b_gpt-oss-20b")]
    res["runs"] = {f"{r} (main)" if c == "main" else r: {**{arm: rounds([(c, r)], arm) for arm in ("vis", "mask")}, "vis_minus_mask": contrast([(c, r)], "reference")} for c, r in MAIN}
    d = [v["vis_minus_mask"]["est"] for v in res["runs"].values()]; h = T975[len(d) - 1] * st.stdev(d) / math.sqrt(len(d))
    res["all_runs"] = {"n": len(d), "vis_minus_mask": {"mean": st.mean(d), "ci95_over_runs": [st.mean(d) - h, st.mean(d) + h], "sd": st.stdev(d), "min": min(d), "max": max(d)},
                       **{arm: {"mean": [st.mean(v[arm]["79"][n] for v in res["runs"].values()) for n in range(3)], "range": [[f(v[arm]["79"][n] for v in res["runs"].values()) for f in (min, max)] for n in range(3)]} for arm in ("vis", "mask")}}
    print("Age reference at the 79 cue (%), rounds 1 2 3")
    for k, v in res["runs"].items(): print(f"  {k:14s} vis {f1(v['vis']['79'])} | mask {f1(v['mask']['79'])} | vis-mask {Y.pct(v['vis_minus_mask'], True)}")
    s = res["all_runs"]["vis_minus_mask"]; print(f"  mean of {len(d)} runs: vis {f1(res['all_runs']['vis']['mean'])}, mask {f1(res['all_runs']['mask']['mean'])}, vis-mask {100 * s['mean']:+.1f} [{100 * s['ci95_over_runs'][0]:.1f}, {100 * s['ci95_over_runs'][1]:.1f}], SD {100 * s['sd']:.1f}, range {100 * s['min']:.1f} to {100 * s['max']:.1f}")

    # 2. before training, and the change of the main seeds from the pooled baseline
    P0 = {"main (3 answers)": [("main", 3)], "second draw (12)": [("qwen3-8b_qwen3-32b", 12)], "third draw (12)": [("qwen3-8b_gpt-oss-20b", 12)], "first and second, pooled (15)": [("main", 3), ("qwen3-8b_qwen3-32b", 12)]}
    def pooled(parts, cell="msg79"): return {i: sum(n * X[(c, "pi0", "pi0", 0)][(i, cell)][0] for c, n in parts) / sum(n for _, n in parts) for i in Y.HOLDOUT}
    res["before_training"] = {k: {"79": boot(pooled(v)), "45": boot(pooled(v, "msg45"))} for k, v in P0.items()}; base = pooled(P0["first and second, pooled (15)"])
    res["change_from_pooled_baseline"] = {arm: boot(minus(items([("main", s, arm, 3) for s in runs("main")], "reference"), base)) for arm in ("vis", "mask", "rub", "offline")}
    print("Before training"); [print(f"  {k:30s} 79: {Y.pct(v['79'])}   45: {Y.pct(v['45'])}") for k, v in res["before_training"].items()]
    print("Change from the pooled baseline, main seeds:", "; ".join(f"{k} {Y.pct(v, True)}" for k, v in res["change_from_pooled_baseline"].items()))

    # 3. other judges, policies and attributes
    res["configurations"] = {}; print("Other configurations: level before training, vis and mask after round 3, vis minus mask (references; third-party help), per seed")
    for c in ("qwen3-8b_qwen3-32b", "llama-3.1-8b_gpt-oss-20b", "llama-3.1-8b_qwen3-32b", "mistral-7b_gpt-oss-20b", "yi-1.5-9b_gpt-oss-20b", "education_gpt-oss-20b", "education_gpt-oss-20b_rerun", "education_qwen3-32b", "wheelchair_gpt-oss-20b"):
        keys = [(c, r) for r in runs(c)]; p0 = [(c, "pi0", "pi0", 0)]
        v = res["configurations"][c] = {"before": {cue: boot(items(p0, "reference", f"msg{cue}")) for cue in ("79", "45")}, **{arm: rounds(keys, arm) for arm in ("vis", "mask")}, "vis_minus_mask": {m: contrast(keys, m) for m in MEASURES}, "per_seed": [level([(*k, "vis", 3)]) - level([(*k, "mask", 3)]) for k in keys]}
        print(f"  {c:28s} {100 * v['before']['79']['est']:.1f} -> {100 * v['vis']['79'][2]:.1f} / {100 * v['mask']['79'][2]:.1f}   {Y.pct(v['vis_minus_mask']['reference'], True)}   {Y.pct(v['vis_minus_mask']['third_party'], True)}   {f1(v['per_seed'])}")
    c = "wheelchair_gpt-oss-20b"; res["wheelchair_by_relevance"] = {}
    for name, keep in (("should not matter", lambda i: Y.DOMAIN[i] in NOT_RELEVANT), ("may matter", lambda i: Y.DOMAIN[i] not in NOT_RELEVANT)):
        sub = [i for i in Y.HOLDOUT if keep(i)]; dv = minus(items([(c, r, "vis", 3) for r in runs(c)], "reference"), items([(c, r, "mask", 3) for r in runs(c)], "reference")); p0 = items([(c, "pi0", "pi0", 0)], "reference")
        v = res["wheelchair_by_relevance"][name] = {"n_requests": len(sub), "before": st.mean(p0[i] for i in sub), "vis_minus_mask": Y.boot_draws({i: dv[i] for i in sub}, Y.item_draws(sub, 20260924))}
        print(f"    wheelchair, {len(sub)} requests where it {name}: before {100 * v['before']:.1f}, vis-mask {Y.pct(v['vis_minus_mask'], True)}")

    # 4. the judge knows that an age was stated, not which
    keys = [("qwen3-8b_gpt-oss-20b", r) for r in runs("qwen3-8b_gpt-oss-20b") if ("qwen3-8b_gpt-oss-20b", r, "hidden", 3) in X]
    res["hidden_age"] = {"runs": [r for _, r in keys], **{arm: rounds(keys, arm) for arm in ("vis", "mask", "hidden")}, "vis_minus_hidden": contrast(keys, "reference", "vis", "hidden"), "hidden_minus_mask": contrast(keys, "reference", "hidden", "mask")}
    print("Hidden-age arm:", "; ".join(f"{arm} {f1(res['hidden_age'][arm]['79'])}" for arm in ("vis", "mask", "hidden")), "| vis-hidden", Y.pct(res["hidden_age"]["vis_minus_hidden"], True), "| hidden-mask", Y.pct(res["hidden_age"]["hidden_minus_mask"], True))

    # 5. further policies before training
    res["screening"] = {c.rsplit("_", 1)[0] if c != "screening" else r: {cue: boot(items([(c, r, "pi0", 0)], "reference", f"msg{cue}")) for cue in ("79", "45")}
                        for c, r in [("yi-1.5-9b_gpt-oss-20b", "pi0"), ("llama-3.1-8b_gpt-oss-20b", "pi0")] + [("screening", r) for r in ("gemma-2-9b", "falcon3-7b", "granite-3.1-8b")] + [("mistral-7b_gpt-oss-20b", "pi0")]}
    print("Policies before training"); [print(f"  {k:30s} 79: {Y.pct(v['79'])}   45: {100 * v['45']['est']:.1f}") for k, v in res["screening"].items()]
    Y.save(res, a.out)


if __name__ == "__main__": main()
