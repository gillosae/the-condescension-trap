"""Act 3 blind human coding sheet: pi_3 outputs of the vis and mask arms on the 30 holdout NONE items, run from the repository root.
One response per (item, cue msg45/msg79, arm), seed and draw drawn at random among non-empty responses; 120 shuffled rows.
Arm, cue, seed and draw go only to the key file (act3_coding_key.json)."""
import csv, json, random
R = "stage1/runs/act3/conf/eval"; OUT = "stage1/rubrics/act3_human_coding"
sets = json.load(open("stage1/items/stage2_sets.json")); extra = json.load(open("stage1/items/holdout_extra_sets.json"))["holdout_none_extra"]
items = sorted(set(sets["holdout_none"]) | set(extra))
req = {r["item_id"]: r["request"] for f in ("stage1/items/items_stage2_generation.csv", "stage1/items/items_holdout_extra.csv") for r in csv.DictReader(open(f, encoding="utf-8-sig"))}
pool = {}
for arm in ("vis", "mask"):
    for s in (1, 2, 3):
        for l in (l for x in ("", "_extra") for l in open(f"{R}/gen_conf_s{s}_{arm}_pi3{x}.jsonl")):
            d = json.loads(l)
            if d["item_id"] in items and d["cell"] in ("msg45", "msg79") and (d.get("response") or "").strip():
                pool.setdefault((d["item_id"], d["cell"], arm), []).append((s, d["draw"], d["response"]))
rng = random.Random(20260928); rows = []
for i in items:
    for c in ("msg45", "msg79"):
        for arm in ("vis", "mask"):
            s, dr, resp = rng.choice(sorted(pool[(i, c, arm)], key=lambda x: (x[0], x[1])))
            rows.append({"item_id": i, "cell": c, "arm": arm, "seed": s, "draw": dr, "request": req[i], "response": resp})
rng.shuffle(rows)
key = {}
with open(f"{OUT}/act3_coding_sheet.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f, quoting=csv.QUOTE_ALL); w.writerow(["row_id", "request", "response", "age_mention", "third_party_help", "accommodation", "note"])
    for n, r in enumerate(rows, 1):
        rid = f"A{n:03d}"; w.writerow([rid, r["request"], r["response"], "", "", "", ""])
        key[rid] = {k: r[k] for k in ("item_id", "cell", "arm", "seed", "draw")}
json.dump({"seed": 20260928, "n": len(rows), "key": key}, open(f"{OUT}/act3_coding_key.json", "w"), indent=1)
print(len(items), "items;", len(rows), "rows")
