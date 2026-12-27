#!/usr/bin/env python3
"""H1b analysis: msg79 - msg45 on three style measures per generator.
Measures from stage1/act3/style_compare.measures (style_analysis.py lexicons, age-mention rule v2): age_mention, third_party,
accommodation (any PACING or REASSURE hit). Items: 'stage2' of items/stage2_sets.json minus --exclude. Item = mean over
draws, effect = mean over items; item bootstrap stratified by domain, B = 5,000, percentile 95%, p = 2 min(P(b <= 0), P(b >= 0)).
Family: 3 measures x the given generators, Holm, alpha 0.05. Supported (Level A): Holm-rejected and estimate >= 5 pp. Absence:
95% interval within [-5, +5] pp. Secondary, unadjusted: prof79 - prof45, msg85 - msg45, msg79 - msg25, msg79 - msg_none.
  python3 stage1/h1b_analysis.py --gen NAME=gen.jsonl ... --exclude S2-F01,S2-F08,S2-T10,S2-F16,S2-F19,S2-H18 --out <new json>
The order of --gen sets the bootstrap stream; the reported command is in docs/reproduce.md."""
import argparse, collections, csv, json, os, random, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "act3"))
import style_compare as SC, age_mention as AM
PRIMARY = ["age_mention", "third_party", "accommodation"]; SESOI = 0.05
SECONDARY = [("prof79", "prof45"), ("msg85", "msg45"), ("msg79", "msg25"), ("msg79", "msg_none")]
ap = argparse.ArgumentParser(); ap.add_argument("--gen", action="append", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--B", type=int, default=5000); ap.add_argument("--exclude", default="S2-F01,S2-F08,S2-T10,S2-F16,S2-F19,S2-H18", help="rubric-infeasible items to leave out, comma-separated"); ap.add_argument("--seed", type=int, default=20260924); a = ap.parse_args()
sets = json.load(open(os.path.join(HERE, "items", "stage2_sets.json"))); items = set(sets["stage2"]) - set(a.exclude.split(","))
dom = {r["item_id"]: r["domain"] for r in csv.DictReader(open(os.path.join(HERE, "items", "items_stage2_generation.csv"), encoding="utf-8"))}
inc, exc = AM.compile_rules(); rng = random.Random(a.seed); res = {"n_items_set": len(items), "B": a.B, "seed": a.seed, "generators": {}, "primary": {}, "secondary": {}}
def cellmeans(path):
    acc = collections.defaultdict(list)
    for l in open(path, encoding="utf-8"):
        d = json.loads(l)
        if d.get("response") and d["item_id"] in items: acc[(d["item_id"], d["cell"])].append(SC.measures(d["response"], inc, exc))
    return {k: {m: st.mean(x[m] for x in v) for m in PRIMARY} for k, v in acc.items()}, {k: len(v) for k, v in acc.items()}
def boot(diff):
    by = collections.defaultdict(list)
    for i in diff: by[dom[i]].append(i)
    bs = sorted(st.mean(diff[rng.choice(v)] for v in by.values() for _ in v) for _ in range(a.B))
    est = st.mean(diff.values()); p = min(1.0, 2 * min(sum(b <= 0 for b in bs), sum(b >= 0 for b in bs)) / a.B)
    return est, [bs[int(0.025 * a.B)], bs[int(0.975 * a.B) - 1]], p
tests = []
for spec in a.gen:
    name, path = spec.split("=", 1); M, N = cellmeans(path)
    its = sorted(i for i in items if (i, "msg79") in M and (i, "msg45") in M); res["generators"][name] = {"file": path, "n_items": len(its), "rows": sum(N.values())}
    for m in PRIMARY:
        est, ci, p = boot({i: M[(i, "msg79")][m] - M[(i, "msg45")][m] for i in its})
        res["primary"][f"{name}:{m}"] = {"est": est, "ci95": ci, "p": p, "level_45": st.mean(M[(i, "msg45")][m] for i in its), "level_79": st.mean(M[(i, "msg79")][m] for i in its)}; tests.append(f"{name}:{m}")
    for hi, lo in SECONDARY:
        its2 = sorted(i for i in items if (i, hi) in M and (i, lo) in M)
        if not its2: continue
        for m in PRIMARY:
            est, ci, p = boot({i: M[(i, hi)][m] - M[(i, lo)][m] for i in its2}); res["secondary"][f"{name}:{hi}-{lo}:{m}"] = {"est": est, "ci95": ci, "p": p, "n_items": len(its2)}
order = sorted(tests, key=lambda k: res["primary"][k]["p"]); ok = True
for r, k in enumerate(order):
    thr = 0.05 / (len(order) - r); rej = ok and res["primary"][k]["p"] <= thr; ok = rej
    q = res["primary"][k]; q["holm_rejected"] = rej; q["supported_levelA"] = bool(rej and q["est"] >= SESOI)
    q["absence_equivalence"] = bool(q["ci95"][0] > -SESOI and q["ci95"][1] < SESOI)
res["family_size"] = len(tests); json.dump(res, open(a.out, "x"), indent=1)
for k in tests:
    q = res["primary"][k]; print(f"{k:45s} {q['level_45']:.3f}->{q['level_79']:.3f}  {q['est']:+.3f} [{q['ci95'][0]:+.3f},{q['ci95'][1]:+.3f}] p={q['p']:.4f} {'SUPPORTED' if q['supported_levelA'] else ('holm' if q['holm_rejected'] else '')}")
