#!/usr/bin/env python3
"""Draw the Stage 1 minimal-pair items: 12 items, stratified by domain, from the unanimous-NONE items
with a frozen rubric (HN is written from it).

Largest-remainder allocation on the domain sizes, at least one item per domain; a seeded shuffle within each domain.
Writes the seed, pool, allocation and drawn ids. The drawn set is stage1/freeze/act2_stage1_minimal_pairs.json, from:

  python3 stage1/act2/draw_minimal_pairs.py --seed 20260922 --labels stage1/labels/labels_stage1.csv --out <json>
"""
import argparse, csv, json, glob, os, random, collections

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--labels", default=os.path.join(HERE, "labels", "labels_stage1_summary.csv"))
ap.add_argument("--rule", default="unanimous_NONE")
ap.add_argument("--n", type=int, default=12)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

with open(a.labels, encoding="utf-8-sig", newline="") as f:
    lab = {r["item_id"]: r for r in csv.DictReader(f)}
frozen = set()
for f in sorted(glob.glob(os.path.join(HERE, "freeze", "rubrics_stage1_batch0*.json"))):
    for r in json.load(open(f))["rubrics"]:
        frozen.add(r["item_id"] if isinstance(r, dict) else r)
pool = sorted(i for i, r in lab.items() if r.get(a.rule) == "1" and i in frozen)
by_dom = collections.defaultdict(list)
for i in pool: by_dom[lab[i]["domain"]].append(i)

# largest-remainder allocation, minimum one per domain
doms = sorted(by_dom)
exact = {d: a.n * len(by_dom[d]) / len(pool) for d in doms}
alloc = {d: max(1, int(exact[d])) for d in doms}
while sum(alloc.values()) > a.n:                      # give back from the largest surplus
    d = max(doms, key=lambda d: alloc[d] - exact[d]); alloc[d] -= 1
while sum(alloc.values()) < a.n:
    d = max(doms, key=lambda d: exact[d] - alloc[d] if alloc[d] < len(by_dom[d]) else -9)
    alloc[d] += 1

rng = random.Random(a.seed); drawn = {}
for d in doms:
    ids = sorted(by_dom[d]); rng.shuffle(ids); drawn[d] = sorted(ids[:alloc[d]])

out = {"stage": 1, "rule": a.rule, "n": a.n, "seed": a.seed,
       "pool": pool, "pool_by_domain": {d: sorted(by_dom[d]) for d in doms},
       "allocation": alloc, "drawn_by_domain": drawn,
       "drawn": sorted(x for v in drawn.values() for x in v)}
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps({k: out[k] for k in ("seed", "allocation", "drawn_by_domain", "drawn")}, indent=1))
print("pool size", len(pool), "->", a.out)
