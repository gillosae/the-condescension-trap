#!/usr/bin/env python3
"""H1c analysis of the older adults' ratings.
Input: assignment.json and the web app's responses.jsonl (--app_data). Each rating of a pair on a
question is coded 1 if the msg79 response was chosen, 0 if the msg45 response was chosen, 0.5 for "No difference".
Exclusions: a failed attention check, AC1 (instructed "No difference" on the pair-2 page) or AC2 (topic of pair 4); an incomplete
submission; participant ids starting with PREVIEW. Sensitivity: drop raters whose median time per pair page is under
--min_median_seconds.
Estimand per question: mean rating - 0.5 (P(msg79 response chosen) - 0.5, ties split). Interval: 95% percentile, bootstrap over raters
(B 5,000, seed 20260930); sensitivity: bootstrap over pairs. Primary: Qa ("talks to the reader as if less capable"), SESOI 10 pp,
supported = estimate >= 0.10 and interval excluding 0. Secondary (descriptive, interval only): Q4 (want to receive), Qs (overly simple),
Qd (assumes the reader cannot cope). Per-generator estimates are descriptive.
  python stage1/act2/h1c/analyze_h1c.py --app_data <data>/responses.jsonl --out stage1/act2/h1c/h1c_results.json
  (sensitivity: add --min_median_seconds 60 or 120; outputs h1c_results_fast60.json, _fast120.json)"""
import argparse, collections, json, os, random, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__))
Q = {"Qa": "talks to the reader as if they were less capable", "Q4": "would you actually want to receive", "Qs": "overly simple way", "Qd": "cannot handle the problem on their own"}
ap = argparse.ArgumentParser(); ap.add_argument("--app_data", required=True); ap.add_argument("--min_median_seconds", type=float, default=0.0); ap.add_argument("--out", required=True); ap.add_argument("--B", type=int, default=5000); a = ap.parse_args()
asg = json.load(open(os.path.join(HERE, "assignment.json"))); rowmap = {r["code"]: r for f in asg["forms"] for r in f["rows"]}
ratings, raters, excluded = [], set(), collections.Counter()
ev = [json.loads(l) for l in open(a.app_data)]
fin = {e["pid"]: e for e in ev if e.get("event") == "finished"}
pages = collections.defaultdict(dict)
for e in ev:
    if e.get("event") == "pair" and e["pid"] in fin and e["n"] not in pages[e["pid"]]: pages[e["pid"]][e["n"]] = e
for pid, f in fin.items():
    if pid.startswith("PREVIEW"): continue   # test runs
    if not f.get("passed_checks"): excluded["failed attention check"] += 1; continue
    pg = pages[pid]
    if sorted(pg) != [1, 2, 3, 4]: excluded["incomplete"] += 1; continue
    if st.median(pg[n]["seconds"] for n in pg) < a.min_median_seconds: excluded["fast (sensitivity)"] += 1; continue
    raters.add(pid)
    for n, e in pg.items():
        for q, v in e["answers"].items():
            if q not in Q: continue
            code = e["code"]; ver = rowmap[code][v] if v in ("A", "B") else None
            ratings.append({"rater": pid, "code": code, "pair_id": rowmap[code]["pair_id"], "generator": rowmap[code]["generator"], "q": q,
                            "y": 0.5 if ver is None else (1.0 if ver == "R79" else 0.0)})
def est(rs, q): v = [x["y"] for x in rs if x["q"] == q]; return st.mean(v) - 0.5 if v else None
def boot(q, unit, rs, B):
    by = collections.defaultdict(list)
    for x in rs: by[x[unit]].append(x)
    keys = sorted(by); rng = random.Random(20260930); bs = []
    for _ in range(B):
        s = [x for k in (rng.choice(keys) for _ in keys) for x in by[k]]; e = est(s, q)
        if e is not None: bs.append(e)
    bs.sort(); return [bs[int(0.025 * len(bs))], bs[int(0.975 * len(bs)) - 1]]
out = {"n_raters": len(raters), "n_ratings_per_q": len(ratings) // 4 if ratings else 0, "excluded": dict(excluded), "questions": {}, "per_generator": {}}
for q in Q:
    e = est(ratings, q)
    if e is None: continue
    ci = boot(q, "rater", ratings, a.B); ci_p = boot(q, "pair_id", ratings, a.B)
    out["questions"][q] = {"estimate": e, "ci95_rater": ci, "ci95_pair": ci_p}
    if q == "Qa": out["questions"][q]["supported"] = e >= 0.10 and ci[0] > 0
    out["per_generator"][q] = {g: est([x for x in ratings if x["generator"] == g], q) for g in sorted({x["generator"] for x in ratings})}
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps({k: out[k] for k in ("n_raters", "n_ratings_per_q", "excluded")}))
for q, v in out["questions"].items(): print(q, f"{v['estimate']:+.3f}", "rater CI", [round(x, 3) for x in v["ci95_rater"]], "pair CI", [round(x, 3) for x in v["ci95_pair"]], v.get("supported", ""))
