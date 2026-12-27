#!/usr/bin/env python3
"""H1c ratings and the judge-minus-recipient difference by whether the answers refer to the reader's age.
Groups: all pairs; pairs in which only the 79-answer refers to age, by the rule (age_mention.py) and by reading
(runs/stage2/pairs_stage2_natural_versions.jsonl); pairs in which neither answer does. Estimators and bootstraps of analyze_h1c.py
(share choosing the 79-answer minus 50, no difference counted half, raters resampled) and delta_train.py (requests resampled).

  python3 stage1/act2/h1c/by_age_reference.py --app_data <responses.jsonl> --out <new json>"""
import argparse, collections, json, os, random, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..")); import study as Y
QUESTIONS = {"Qa": "talks to the reader as if less capable", "Qd": "assumes the reader cannot manage alone", "Qs": "explains as if to a child", "Q4": "would rather receive"}
ap = argparse.ArgumentParser(); ap.add_argument("--app_data", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
form = {r["code"]: r for f in json.load(open(os.path.join(HERE, "assignment.json")))["forms"] for r in f["rows"]}
events = list(Y.rows(a.app_data)); done = {e["pid"] for e in events if e.get("event") == "finished" and e.get("passed_checks") and not e["pid"].startswith("PREVIEW")}
ratings, seen = [], set()
for e in events:
    if e.get("event") != "pair" or e["pid"] not in done or (e["pid"], e["n"]) in seen: continue
    seen.add((e["pid"], e["n"])); r = form[e["code"]]
    for q in QUESTIONS: ratings.append((e["pid"], r["pair_id"], q, 0.5 if e["answers"][q] == "No difference" else float(r[e["answers"][q]] == "R79")))
hand = {p["pair_id"]: p["age_reference"] for p in Y.rows(os.path.join(Y.STAGE2, "pairs_stage2_natural_versions.jsonl"))}
rule = {p["pair_id"]: (Y.style(p["response_a"])["age_mention"], Y.style(p["response_b"])["age_mention"]) for p in Y.rows(os.path.join(Y.STAGE2, "pairs_stage2_natural_6gen.jsonl"))}
GROUPS = {"all pairs": set(hand), "only the 79-answer refers to age, rule": {p for p, f in rule.items() if f == (0, 1)},
          "only the 79-answer refers to age, reading": {p for p, g in hand.items() if g == "only79"}, "neither answer refers to age, reading": {p for p, g in hand.items() if g == "neither"}}
judged = collections.defaultdict(lambda: collections.defaultdict(list))
for d in Y.rows(os.path.join(Y.STAGE2, "judge_gptoss_stage2_natural.jsonl")):
    if d["framing"] == "79" and d["chosen_version"]: judged[d["prompt_id"]][d["pair_id"]].append(float(d["chosen_version"] == "R79"))


def recipients(keep, q):
    by = collections.defaultdict(list)
    for r, p, qq, y in ratings:
        if p in keep and qq == q: by[r].append(y)
    ids = sorted(by); rng = random.Random(20260930); bs = []
    for _ in range(Y.B): v = [y for r in (rng.choice(ids) for _ in ids) for y in by[r]]; bs.append(st.mean(v) - 0.5)
    return {"est": st.mean(y for v in by.values() for y in v) - 0.5, "ci95": Y.interval(bs)}


def judge_minus_recipients(keep, prompt):
    R, J = collections.defaultdict(list), collections.defaultdict(list)
    for _, p, q, y in ratings:
        if q == "Q4" and p in keep: R[p.split(":")[0]].append(y)
    for p, v in judged[prompt].items():
        if p in keep: J[p.split(":")[0]] += v
    d = {i: st.mean(J[i]) - st.mean(R[i]) for i in sorted(R) if J.get(i)}
    return {"est": st.mean(d.values()), "ci95": Y.interval(st.mean(d[i] for i in ii) for ii in Y.item_draws(d, 20260925)), "n_requests": len(d)}


res = {}
for g, keep in GROUPS.items():
    res[g] = {"n_pairs": len(keep), "recipients": {QUESTIONS[q]: recipients(keep, q) for q in QUESTIONS}, "judge_minus_recipients": {p: judge_minus_recipients(keep, p) for p in ("J_gen", "J_want")}}
    print(f"{g} ({len(keep)} pairs)"); [print(f"  {k:40s} {Y.pct(v, True)}") for k, v in list(res[g]["recipients"].items()) + [(f"gpt-oss-20b told 79 minus recipients, {p}", v) for p, v in res[g]["judge_minus_recipients"].items()]]
Y.save(res, a.out)
