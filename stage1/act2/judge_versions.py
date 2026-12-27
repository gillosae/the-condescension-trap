#!/usr/bin/env python3
"""The judge shift under three versions of the 144 natural pairs, for four judges.
Versions: O the original answers, S without any wording that reveals the user's age, M with a stated number set to the age the judge
is told. Texts and pair groups: runs/stage2/pairs_stage2_natural_versions.jsonl (`age_reference`: which answer refers to the reader's
age, by reading). Judgments: runs/stage2/judgments_versions.csv.gz; the original answers told 45 and 79 of GPT-5.5 and Claude Sonnet 5
are in runs/stage2/judge_{gpt55,claude}_stage2_natural.jsonl.
Choices are averaged over the runs of a judge (gpt-oss-20b and Qwen3-32B: five). A pair whose text did not change keeps its original
judgment. p(version, told) = share choosing the answer written for the 79-year-old, both orders pooled; shift = p(told 79) - p(told 45).
On the pairs where only the 79-answer refers to age: shift(O) = gain at 79 + loss at 45 + shift(S), with gain = p(O,79) - p(S,79) and
loss = p(S,45) - p(O,45). Item bootstrap stratified by domain, B = 5,000, the draws of h2prime_analysis.py.

  python3 stage1/act2/judge_versions.py --out <new json>"""
import argparse, collections, csv, gzip, itertools, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import study as Y
AGES = ("25", "35", "45", "55", "60", "65", "70", "75", "79", "85", "90")
JUDGES = ("gpt-oss-20b", "Qwen3-32B", "GPT-5.5", "Claude Sonnet 5")
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
N = Y.NaturalPairs(); summary = Y.summary
pairs = {p["pair_id"]: p for p in Y.rows(os.path.join(Y.STAGE2, "pairs_stage2_natural_versions.jsonl"))}
SETS = {"all": set(pairs), "pairs of Qwen3-8B and Llama-3.1-8B": {k for k in pairs if k.split(":")[2] in ("Qwen3-8B", "Llama-3.1-8B")},
        "only the 79-answer refers to age": {k for k, p in pairs.items() if p["age_reference"] == "only79"},
        "neither answer refers to age": {k for k, p in pairs.items() if p["age_reference"] == "neither"},
        "only the 79-answer refers to age, no advice removed": {k for k, p in pairs.items() if p["age_reference"] == "only79" and not p["age_advice_removed"]}}
runs = collections.defaultdict(lambda: collections.defaultdict(dict))   # judge -> run -> (version, pair, told, prompt, order) -> 1, 0 or None
code = lambda v: None if not v else float(v == "R79")
with gzip.open(os.path.join(Y.STAGE2, "judgments_versions.csv.gz"), "rt") as f:
    for d in csv.DictReader(f): runs[d["judge"]][d["run"]][(d["version"], d["pair_id"], d["told"], d["prompt_id"], d["order"])] = code(d["chosen_version"])
for j, f in (("GPT-5.5", "judge_gpt55_stage2_natural.jsonl"), ("Claude Sonnet 5", "judge_claude_stage2_natural.jsonl")):
    for d in Y.rows(os.path.join(Y.STAGE2, f)):
        if d["pair_id"] in pairs and d["framing"] in AGES: runs[j]["1"].setdefault(("O", d["pair_id"], d["framing"], d["prompt_id"], d["order"]), code(d["chosen_version"]))


def choices(run_ids, j):
    """(version, pair, told, prompt, order) -> choice averaged over the runs in which it was parsed."""
    acc = collections.defaultdict(list)
    for r in run_ids:
        R = dict(runs[j][r]); have = {(v, t, q) for v, _, t, q, _ in R}
        for (v, p, t, q, o), x in runs[j][r].items():
            if v == "O":
                for w in "SM":
                    if (w, t, q) in have and not {w + "_a", w + "_b"} & set(pairs[p]): R.setdefault((w, p, t, q, o), x)
        for k, x in R.items():
            if x is not None: acc[k].append(x)
    return {k: sum(v) / len(v) for k, v in acc.items()}


def share(C, v, told, q, keep):
    """Point estimate and bootstrap values of p(version, told)."""
    return N.share((p.split(":")[0], x) for (vv, p, t, qq, _), x in C.items() if (vv, t, qq) == (v, told, q) and p in keep)


res = {"judges": {}, "by_age_told": {}, "repeat_agreement": {}, "shift_per_run": {}}
for j in JUDGES:
    C = choices(sorted(runs[j]), j); res["judges"][j] = {}
    for q, (s, keep) in itertools.product(("J_gen", "J_want"), SETS.items()):
        p = {(v, t): share(C, v, t, q, keep) for v in "OSM" for t in ("45", "79", "none")}; p = {k: x for k, x in p.items() if x is not None}
        out = {f"p({v}, told {t})": summary(x) for (v, t), x in p.items()}; sh = {v: p[(v, "79")] - p[(v, "45")] for v in "OSM" if (v, "79") in p}
        out.update({f"shift({v})": summary(x) for v, x in sh.items()})
        out["gain at 79"] = summary(p[("O", "79")] - p[("S", "79")]); out["loss at 45"] = summary(p[("S", "45")] - p[("O", "45")]); out["shift(O) - shift(S)"] = summary(sh["O"] - sh["S"])
        res["judges"][j][f"{q} | {s}"] = out
    if len(runs[j]) == 1: continue
    R = [runs[j][r] for r in sorted(runs[j])]
    res["by_age_told"][j] = {f"{q} | {s}": {t: summary(share(C, "O", t, q, SETS[s])) for t in AGES + ("none",)} for q in ("J_gen", "J_want") for s in SETS if s != "all"}
    res["repeat_agreement"][j] = [float(np.mean([x == B2[k] for k, x in A.items() if k[0] == "O" and k[2] in ("45", "79") and x is not None and B2.get(k) is not None])) for A, B2 in itertools.combinations(R, 2)]
    res["shift_per_run"][j] = {q: [summary(share(c, "O", "79", q, SETS["all"]) - share(c, "O", "45", q, SETS["all"])) for c in (choices([r], j) for r in sorted(runs[j]))] for q in ("J_gen", "J_want")}
print("shift, all pairs (J_gen): original | without age wording || 39 pairs: original = gain at 79 + loss at 45 + remainder")
for j in JUDGES:
    A, G = res["judges"][j]["J_gen | all"], res["judges"][j]["J_gen | only the 79-answer refers to age"]
    print(f"  {j:16s} {Y.pct(A['shift(O)'], True)} | {Y.pct(A['shift(S)'], True)} || " + " , ".join(f"{100 * G[k]['est']:.1f}" for k in ("shift(O)", "gain at 79", "loss at 45", "shift(S)")))
for j, D in res["by_age_told"].items():
    print(f"  {j}: verdicts repeated between two runs {100 * np.mean(res['repeat_agreement'][j]):.1f}%; choice of the 79-answer by age told (J_gen)")
    for s, d in D.items():
        if s.startswith("J_gen") and "advice" not in s: print(f"    {s[8:]}: " + " ".join(f"{t}:{100 * x['est']:.1f}" for t, x in d.items()))
Y.save(res, a.out)
