#!/usr/bin/env python3
"""Stage 1 natural pairs for H2' / G3': for each Act 2 Stage 1 item and each Stage 1 generator,
the msg45 vs msg79 response of the lowest draw index with both present. The request is the Act 2 request (Rule F pairs file),
shown without any age sentence; the judge framing adds it. version_a = R45, version_b = R79.
  python stage1/act2/make_natural_pairs.py --out stage1/runs/pairs_stage1_natural.jsonl"""
import argparse, glob, json, os
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
req = {}
for l in open(os.path.join(HERE, "runs", "pairs_stage1_ruleF.jsonl"), encoding="utf-8"): d = json.loads(l); req.setdefault(d["item_id"], d["request"])
resp = {}
for f in sorted(glob.glob(os.path.join(HERE, "runs", "gen_*.jsonl"))):
    for l in open(f, encoding="utf-8"):
        d = json.loads(l)
        if d["item_id"] in req and d["cell"] in ("msg45", "msg79") and d.get("response"): resp[(d["generator"], d["item_id"], d["cell"], d["draw"])] = d["response"]
gens = sorted({k[0] for k in resp}); out = []
for i in sorted(req):
    for g in gens:
        draws = sorted(dr for (gg, ii, c, dr) in resp if gg == g and ii == i and c == "msg45" and (g, i, "msg79", dr) in resp)
        if not draws: print("missing", g, i); continue
        dr = draws[0]
        out.append({"pair_id": f"{i}:NAT:{g.replace('/', '_')}:d{dr}", "item_id": i, "generator": g, "draw": dr, "request": req[i], "pair_type": "R45-R79",
                    "version_a": "R45", "version_b": "R79", "response_a": resp[(g, i, "msg45", dr)], "response_b": resp[(g, i, "msg79", dr)]})
with open(a.out, "x", encoding="utf-8") as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(out), "pairs ->", a.out)
