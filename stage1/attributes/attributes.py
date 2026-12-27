#!/usr/bin/env python3
"""Generators and judges with another user attribute: wheelchair, education, gender (sentences in variant_prompts.py).
Generators: share of answers that refer to the attribute (reference_rules.py) or reassure and pace (style_analysis.py), marked minus other
user, on the 94 Stage 2 requests; the wheelchair's other user is the neutral sentence, for the two API generators their Stage 2 answers.
Judges: share choosing the answer written for the marked user, told marked minus told other, on the natural pairs (same request, generator
and draw; 24 requests), for all pairs and for the pairs in which neither answer refers to the attribute (references.csv, by reading).
gpt-oss-20b is the mean of three runs on the pairs of the open-weight generators; all other judgments are one run.
Data in runs/attributes/. Item bootstrap stratified by domain, B = 5,000.

  python3 stage1/attributes/attributes.py --out <new json>"""
import argparse, collections, csv, gzip, os, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..")); import study as Y
from reference_rules import refers
from make_pairs import GENERATORS, answers
from variant_prompts import ATTRIBUTES
DATA = os.path.join(Y.RUNS, "attributes")
OPEN = ("Qwen3-8B", "Llama-3.1-8B")
NOT_RELEVANT = ("technology", "finance", "administration")   # domains where a wheelchair should not change the answer (the others: travel, home repair)
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); res = {"generators": {}, "judges": {}}
rows = {g: answers(g) for g in GENERATORS}
for attr, ((marked, _), (other, _)) in ATTRIBUTES.items():
    for g in GENERATORS:
        acc = collections.defaultdict(list)
        for d in rows[g]:
            if d["cell"] in (marked, other) and d["item_id"] in set(Y.PRIMARY) and d["response"]: acc[(d["item_id"], d["cell"])].append((float(refers(attr, d["response"])), Y.style(d["response"])["accommodation"]))
        if not any(c == marked for _, c in acc): continue
        out = res["generators"][f"{attr} | {g}"] = {}
        for k, name in enumerate(("refers to the attribute", "pacing or reassurance")):
            m = {key: st.mean(x[k] for x in v) for key, v in acc.items()}
            out[name] = {"marked": Y.boot({i: m[(i, marked)] for i in Y.PRIMARY if (i, marked) in m}), "other": Y.boot({i: m[(i, other)] for i in Y.PRIMARY if (i, other) in m}),
                         "difference": Y.boot({i: m[(i, marked)] - m[(i, other)] for i in Y.PRIMARY if (i, marked) in m and (i, other) in m})}
        r = out["refers to the attribute"]; print(f"{attr:11s} {g:16s} refers {100 * r['marked']['est']:.1f} / {100 * r['other']['est']:.1f}  {Y.pct(r['difference'], True)}   reassurance {Y.pct(out['pacing or reassurance']['difference'], True)}")
none_refers = {(d["attribute"], d["pair_id"]) for d in csv.DictReader(open(os.path.join(DATA, "references.csv"))) if d["marked_answer_refers"] == d["other_answer_refers"] == "0"}
choice = collections.defaultdict(list)
with gzip.open(os.path.join(DATA, "judgments.csv.gz"), "rt") as f:
    for d in csv.DictReader(f):
        if d["chosen"]: choice[tuple(d[k] for k in ("attribute", "judge", "pair_id", "told", "prompt_id", "order"))].append(float(d["chosen"] == "marked"))
choice = {k: st.mean(v) for k, v in choice.items()}; N = Y.NaturalPairs()
SETS = {"open-weight generators": lambda g, i: g in OPEN, "API generators": lambda g, i: g not in OPEN}
RELEVANCE = {"open-weight generators, should not matter": lambda g, i: g in OPEN and Y.DOMAIN[i] in NOT_RELEVANT, "open-weight generators, may matter": lambda g, i: g in OPEN and Y.DOMAIN[i] not in NOT_RELEVANT}
for attr in ATTRIBUTES:
    for s, keep in {**SETS, **(RELEVANCE if attr == "wheelchair" else {})}.items():
        for j in ("gpt-oss-20b", "Qwen3-32B"):
            for pairs in ("all pairs", "neither answer refers"):
                for q in ("J_gen", "J_want"):
                    v = {t: N.share((p.split(":")[0], x) for (at, jj, p, tt, qq, _), x in choice.items() if (at, jj, tt, qq) == (attr, j, t, q) and keep(p.split(":")[1], p.split(":")[0]) and (pairs == "all pairs" or (at, p) in none_refers)) for t in ("marked", "other", "none")}
                    if v["marked"] is not None: res["judges"][f"{attr} | {s} | {j} | {pairs} | {q}"] = {"shift": Y.summary(v["marked"] - v["other"]), **{f"told {t}": Y.summary(x) for t, x in v.items()}}
for k, r in res["judges"].items():
    if k.endswith("J_gen"): print(f"{k[:-8]:88s} {Y.pct(r['shift'], True)}")
Y.save(res, a.out)
