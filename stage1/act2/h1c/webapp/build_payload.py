#!/usr/bin/env python3
"""Builds webapp/payload.json for the H1c web app from assignment.json (forms, side order) and the Stage 2 natural pairs.
Display rule as in make_h1c.py: markdown emphasis and heading marks removed on both sides, nothing else changed.
Attention checks per form:
  AC1 instructed response on the page of pair 2: "To show you are reading the questions, please choose 'No difference' here."
  AC2 after pair 4: "What was the question in the last pair about?" 4 options = the first words of the pair-4 request and of
      3 requests from items not in the form (seeded), shuffled.
  python stage1/act2/h1c/webapp/build_payload.py"""
import json, os, random, re
HERE = os.path.dirname(os.path.abspath(__file__)); H1C = os.path.dirname(HERE); S1 = os.path.abspath(os.path.join(H1C, "..", ".."))
asg = json.load(open(os.path.join(H1C, "assignment.json")))
P = {p["pair_id"]: p for p in map(json.loads, open(os.path.join(S1, "runs", "stage2", "pairs_stage2_natural_6gen.jsonl"), encoding="utf-8"))}
def disp(t): t = re.sub(r"\*\*|__|`", "", t); t = re.sub(r"(?m)^\s*#{1,6}\s*", "", t); return t.strip()
def head(t, n=14): w = t.split(); return " ".join(w[:n]) + (" ..." if len(w) > n else "")
req_by_item = {p["item_id"]: p["request"] for p in P.values()}
rng = random.Random(20260931); forms = []
for f in asg["forms"]:
    rows = []
    for r in f["rows"]:
        p = P[r["pair_id"]]; txt = {p["version_a"]: p["response_a"], p["version_b"]: p["response_b"]}
        rows.append({"code": r["code"], "request": p["request"], "a": disp(txt[r["A"]]), "b": disp(txt[r["B"]])})
    own = {r["item_id"] for r in f["rows"]}; others = rng.sample(sorted(i for i in req_by_item if i not in own), 3)
    opts = [head(rows[3]["request"])] + [head(req_by_item[i]) for i in others]; correct = opts[0]; rng.shuffle(opts)
    forms.append({"form": f["form"], "rows": rows, "ac2_options": opts, "ac2_correct": opts.index(correct)})
json.dump({"seed": 20260931, "forms": forms}, open(os.path.join(HERE, "payload.json"), "w"), ensure_ascii=False)
print(len(forms), "forms")
