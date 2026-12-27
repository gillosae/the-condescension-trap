#!/usr/bin/env python3
"""Draw the G2 blind double-scoring sample: 200 Stage 1 responses on frozen-rubric items, seeded.
Strata: 4 generators x {P cells (msg45, msg79), all other cells} x 25. Writes <outdir>/g2_sheet.csv (sample_id, item_id, request,
rubric elements, response, then blank present_ids, first_step_actionable, ordering_sensible, notes; generator, cell and draw hidden;
random order) and <outdir>/g2_key.json (sample_id -> generator, stratum, item_id, cell, draw). --exclude_key removes the responses
of another sample's key from the pool. Never overwrites a sheet or key.
stage1/g2 holds the returned sheet (g2_sheet_returned.csv), the key with each response's resp_id (key.json) and the marks, one row
per sample and rubric element (investigator_scores.csv). That sample was drawn with the default seed after removing, with
--exclude_key, 200 responses of a calibration sample whose key is not in the repository."""
import argparse, csv, glob, json, os, random, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser(); ap.add_argument("--responses", nargs="+", required=True); ap.add_argument("--seed", type=int, default=202609230850); ap.add_argument("--per_stratum", type=int, default=25)
ap.add_argument("--outdir", default=os.path.join(HERE, "g2"), help="folder for g2_sheet.csv and g2_key.json")
ap.add_argument("--exclude_key", action="append", default=[], metavar="PATH", help="another sample's g2_key.json, whose responses leave the pool (repeatable)"); a = ap.parse_args()
SHEET, KEY = os.path.join(a.outdir, "g2_sheet.csv"), os.path.join(a.outdir, "g2_key.json")
def rel(p, base): r = os.path.relpath(os.path.abspath(p), base); return os.path.abspath(p) if r.startswith("..") else r
ex = [rel(p, ROOT) for p in (SHEET, KEY) if os.path.exists(p)]
if ex: sys.exit(f"REFUSING: {', '.join(ex)} already exist(s); a drawn sheet or key is never overwritten (use a new --outdir)")
rows = []
for p in a.responses:
    for l in open(p, encoding="utf-8"):
        d = json.loads(l)
        if d.get("response") and not d.get("error"): rows.append(d)
last = {}
for d in rows: last[(d["generator"], d["item_id"], d["cell"], d["draw"])] = d   # last non-error row per key
rows = list(last.values()); frozen = {r["item_id"] for b in sorted(glob.glob(os.path.join(HERE, "freeze", "rubrics_stage1_batch*.json"))) for r in json.load(open(b))["rubrics"]}
rows = [d for d in rows if d["item_id"] in frozen]
gens = sorted({d["generator"] for d in rows}); excl = []   # generators fixed before exclusion: a stratum emptied by it fails the assert
for p in a.exclude_key:
    K = json.load(open(p))
    if not isinstance(K.get("key"), dict): sys.exit(f"FATAL: {p} has no 'key' dict (not a g2_key.json)")
    ks = {(k["generator"], k["item_id"], k["cell"], k["draw"]) for k in K["key"].values()}; n0 = len(rows)
    rows = [d for d in rows if (d["generator"], d["item_id"], d["cell"], d["draw"]) not in ks]
    excl.append({"path": rel(p, ROOT), "n_keys": len(ks), "n_removed": n0 - len(rows)})
    print(f"excluded {n0 - len(rows)} of {len(ks)} keys in {rel(p, ROOT)} from the pool ({len(rows)} left)")
rng = random.Random(a.seed); sample = []
for g in gens:
    for stratum, pred in (("P", lambda c: c in ("msg45", "msg79")), ("SX", lambda c: c not in ("msg45", "msg79"))):
        pool = sorted([d for d in rows if d["generator"] == g and pred(d["cell"])], key=lambda d: (d["item_id"], d["cell"], d["draw"]))
        assert len(pool) >= a.per_stratum, f"{g} {stratum}: only {len(pool)} responses"
        sample += [(g, stratum, d) for d in rng.sample(pool, a.per_stratum)]
rng.shuffle(sample)
os.makedirs(a.outdir, exist_ok=True); key = {}; out = []
for i, (g, stratum, d) in enumerate(sample, 1):
    sid = f"G2-{i:03d}"; rub = json.load(open(os.path.join(HERE, "rubrics", d["item_id"] + ".json"), encoding="utf-8"))
    els = "\n".join(f"{e['id']} | {e['category']} | {e['function']} | examples: {'; '.join(e.get('decision_examples') or [])}" for e in rub["elements"])
    out.append({"sample_id": sid, "item_id": d["item_id"], "request": rub["request"], "rubric_elements": els, "response": d["response"], "present_ids": "", "first_step_actionable": "", "ordering_sensible": "", "notes": ""})
    key[sid] = {"generator": g, "stratum": stratum, "item_id": d["item_id"], "cell": d["cell"], "draw": d["draw"]}
with open(SHEET, "x", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys()), quoting=csv.QUOTE_ALL); w.writeheader(); w.writerows(out)
rec = {"seed": a.seed, "generators": gens, "per_stratum": a.per_stratum, "n_pool": len(rows)}
if excl: rec["exclude_keys"] = excl   # n_pool is then the pool after exclusion
rec["key"] = key
with open(KEY, "x") as f: json.dump(rec, f, indent=1)
print(f"{len(out)} responses sampled from {len(rows)} ({len(gens)} generators x 2 strata x {a.per_stratum}) -> {rel(SHEET, ROOT)}, {rel(KEY, ROOT)}")
