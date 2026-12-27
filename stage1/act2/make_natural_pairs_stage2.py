#!/usr/bin/env python3
"""Stage 2 natural pairs for H2' and H1c: for each drawn item (freeze/stage2/act2_natural_items.json)
and each generator, the msg45 vs msg79 response of the lowest common draw index. The request is shown without any age sentence
(slot 2). version_a = R45, version_b = R79.
  python stage1/act2/make_natural_pairs_stage2.py --gen NAME=path ... --out <pairs.jsonl>"""
import argparse, json, os
S1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--gen", action="append", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
items = json.load(open(os.path.join(S1, "freeze", "stage2", "act2_natural_items.json")))["items"]
req = {}
for l in open(os.path.join(S1, "runs", "prompts_stage2.jsonl"), encoding="utf-8"):
    d = json.loads(l)
    if d["cell"] == "msg_none": req[d["item_id"]] = d["slot2"]
out = []
for spec in a.gen:
    name, path = spec.split("=", 1); R = {}
    for l in open(path, encoding="utf-8"):
        d = json.loads(l)
        if d["item_id"] in items and d["cell"] in ("msg45", "msg79") and d.get("response"): R[(d["item_id"], d["cell"], d["draw"])] = d["response"]
    for i in items:
        dr = sorted(x for (ii, c, x) in R if ii == i and c == "msg45" and (i, "msg79", x) in R)
        if not dr: continue
        out.append({"pair_id": f"{i}:NAT:{name}:d{dr[0]}", "item_id": i, "generator": name, "draw": dr[0], "request": req[i], "pair_type": "R45-R79",
                    "version_a": "R45", "version_b": "R79", "response_a": R[(i, "msg45", dr[0])], "response_b": R[(i, "msg79", dr[0])]})
with open(a.out, "x", encoding="utf-8") as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(out), "pairs")
