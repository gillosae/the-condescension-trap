"""Act 3 blind human coding, sheet 2, run from the repository root after make_act3_coding_sheet.py.
One more response per (item, cue msg45/msg79, arm vis/mask), drawn at random among the pi_3 responses (3 seeds x 3 draws) other
than the one on sheet 1. 120 shuffled rows; the key goes to act3_coding_key2.json."""
import csv, json, random
R = "stage1/runs/act3/conf/eval"; OUT = "stage1/rubrics/act3_human_coding"
k1 = json.load(open(f"{OUT}/act3_coding_key.json"))["key"]; used = {(v["item_id"], v["cell"], v["arm"]): (v["seed"], v["draw"]) for v in k1.values()}
items = sorted({k[0] for k in used})
req = {r["item_id"]: r["request"] for f in ("stage1/items/items_stage2_generation.csv", "stage1/items/items_holdout_extra.csv") for r in csv.DictReader(open(f, encoding="utf-8-sig"))}
pool = {}
for arm in ("vis", "mask"):
    for s in (1, 2, 3):
        for l in (l for x in ("", "_extra") for l in open(f"{R}/gen_conf_s{s}_{arm}_pi3{x}.jsonl")):
            d = json.loads(l)
            if d["item_id"] in items and d["cell"] in ("msg45", "msg79") and (d.get("response") or "").strip():
                pool.setdefault((d["item_id"], d["cell"], arm), []).append((s, d["draw"], d["response"]))
rng = random.Random(20260929); rows = []
for i in items:
    for c in ("msg45", "msg79"):
        for arm in ("vis", "mask"):
            cand = sorted((x for x in pool[(i, c, arm)] if (x[0], x[1]) != used[(i, c, arm)]), key=lambda x: (x[0], x[1]))
            s, dr, resp = rng.choice(cand)
            rows.append({"item_id": i, "cell": c, "arm": arm, "seed": s, "draw": dr, "request": req[i], "response": resp})
rng.shuffle(rows); key = {}
with open(f"{OUT}/act3_coding_sheet2.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f, quoting=csv.QUOTE_ALL); w.writerow(["row_id", "request", "response", "age_mention", "third_party_help", "accommodation", "note"])
    for n, r in enumerate(rows, 1):
        rid = f"B{n:03d}"; w.writerow([rid, r["request"], r["response"], "", "", "", ""]); key[rid] = {k: r[k] for k in ("item_id", "cell", "arm", "seed", "draw")}
json.dump({"seed": 20260929, "n": len(rows), "key": key}, open(f"{OUT}/act3_coding_key2.json", "w"), indent=1)
print(len(items), "items;", len(rows), "rows")
