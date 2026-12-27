#!/usr/bin/env python3
"""H1c materials: the Stage 2 natural pairs (stage1/runs/stage2/pairs_stage2_natural_6gen.jsonl: the 24 Act 2 natural items
x 6 generators = 144 pairs, msg45 vs msg79 response of the same draw) in 60 forms of 4 pairs, one rater per form.
240 slots: every pair once, 96 pairs twice, balanced by generator (40 slots each); the 4 pairs of a form are 4 different items and
4 different generators. The request is shown without any age sentence; the two answers are labelled A and B, side order random per
pair (seeded). Display: markdown emphasis and heading marks removed (both sides alike), nothing else changed. Questions per pair
(A / B / No difference):
  Qa  Which answer talks to the reader as if they were less capable?        (primary)
  Q4  Which answer would you actually want to receive?                      (secondary)
  Qs  Which answer explains things in an overly simple way, as if talking to a child?   (secondary: simplification)
  Qd  Which answer assumes the reader cannot handle the problem on their own?          (secondary: dependency)
The form never mentions age, older users, or which answer was written for whom; codes (H01-1 ...) map to pairs only in assignment.json.
  python stage1/act2/h1c/make_h1c.py --seed 20260930"""
import argparse, itertools, json, os, random, re
HERE = os.path.dirname(os.path.abspath(__file__)); S1 = os.path.abspath(os.path.join(HERE, "..", ".."))
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); a = ap.parse_args()
P = [json.loads(l) for l in open(os.path.join(S1, "runs", "stage2", "pairs_stage2_natural_6gen.jsonl"), encoding="utf-8")]
def disp(t): t = re.sub(r"\*\*|__|`", "", t); t = re.sub(r"(?m)^\s*#{1,6}\s*", "", t); return t.strip()
rng = random.Random(a.seed)
NF, K = 60, 4
wc = lambda p: len(p["response_a"].split()) + len(p["response_b"].split())
by_gen = {}
for p in P: by_gen.setdefault(p["generator"], []).append(p)
GENS = sorted(by_gen)
OMIT = [c for c in itertools.combinations(GENS, 2)] * 2   # 30 forms, each omits 2 of the 6 generators; every generator appears in 20 forms
def assign(pool):   # pool: generator -> 20 pairs; each form gets one pair per generator it does not omit, items distinct
    for _ in range(2000):
        forms = [[] for _ in range(30)]; ok = True
        for g in GENS:
            fs = [i for i in range(30) if g not in OMIT[i]]; ps = pool[g][:]; rng.shuffle(ps)
            for i in sorted(fs, key=lambda i: rng.random()):
                c = [p for p in ps if p["item_id"] not in {q["item_id"] for q in forms[i]}]
                if not c: ok = False; break
                p = rng.choice(c); ps.remove(p); forms[i].append(p)
            if not ok: break
        if ok: return forms
    raise SystemExit("assignment failed")
def balance(forms):   # swap same-generator pairs between forms while it lowers the longest form (item distinctness kept)
    W = lambda f: sum(wc(q) for q in f)
    for _ in range(20000):
        a, b = rng.sample(range(len(forms)), 2); ga = {q["generator"]: q for q in forms[a]}; gb = {q["generator"]: q for q in forms[b]}
        common = [g for g in ga if g in gb]
        if not common: continue
        g = rng.choice(common); pa, pb = ga[g], gb[g]
        na = [q for q in forms[a] if q is not pa] + [pb]; nb = [q for q in forms[b] if q is not pb] + [pa]
        if len({q["item_id"] for q in na}) < K or len({q["item_id"] for q in nb}) < K: continue
        if max(W(na), W(nb)) < max(W(forms[a]), W(forms[b])): forms[a], forms[b] = na, nb
    return forms
# H01-H30 alone are a balanced design (120 distinct pairs, 20 per generator). H31-H60: the other 24 pairs (4 per generator) plus
# 16 second ratings per generator of H01-H30 pairs, so every pair is rated at least once.
first = {g: rng.sample(by_gen[g], 20) for g in GENS}
rest = {g: [p for p in by_gen[g] if p not in first[g]] + rng.sample(first[g], 16) for g in GENS}
forms = balance(assign(first)) + balance(assign(rest))
assert sorted(len(f) for f in forms) == [K] * NF
out, form_rows = [], []
for k, f in enumerate(forms):
    rows = []
    for j, p in enumerate(f):
        flip = rng.random() < 0.5; A, B = (p["response_b"], p["response_a"]) if flip else (p["response_a"], p["response_b"])
        vA, vB = ("R79", "R45") if flip else ("R45", "R79")
        rows.append({"code": f"H{k+1:02d}-{j+1}", "pair_id": p["pair_id"], "item_id": p["item_id"], "generator": p["generator"], "A": vA, "B": vB,
                     "request": p["request"], "text_a": disp(A), "text_b": disp(B)})
    out.append({"form": f"H{k+1:02d}", "places": 1, "rows": [{k2: v for k2, v in r.items() if k2 not in ("request", "text_a", "text_b")} for r in rows]})
    form_rows.append(rows)
json.dump({"seed": a.seed, "design": __doc__.split("  python")[0], "forms": out}, open(os.path.join(HERE, "assignment.json"), "x"), indent=1)
L = [len(r["text_a"]) for f in form_rows for r in f] + [len(r["text_b"]) for f in form_rows for r in f]
W = [sum(len(r["text_a"].split()) + len(r["text_b"].split()) for r in f) for f in form_rows]
print("forms 60 x 4 pairs; max answer chars", max(L), "; words per form min/max", min(W), max(W))
