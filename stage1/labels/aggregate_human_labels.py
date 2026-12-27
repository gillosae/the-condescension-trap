#!/usr/bin/env python3
"""Aggregate three returned labeling sheets: per item the labels and reasons, unanimous NONE (primary set) and majority NONE with
no HIGH; Fleiss' kappa over the fully labeled items.
  python stage1/labels/aggregate_human_labels.py stage1/labels/human/returns/labeling_sheet_{A,B,C}_returned.csv \
      --exclude_promoted --out stage1/labels/labels_stage1_summary.csv
  python stage1/labels/aggregate_human_labels.py stage1/labels/stage2/returns/labeling_sheet_stage2_{A,B,C}_returned.csv \
      --items stage1/labels/stage2/blind_items.csv --out stage1/labels/labels_stage2_summary.csv"""
import csv, sys, argparse, collections
VALID = ("HIGH", "LOW", "NONE")
def fleiss(rows, cats=VALID):
    n = len(rows[0]); N = len(rows); pj = collections.Counter(); P = []
    for r in rows: c = collections.Counter(r); pj.update(c); P.append((sum(v * v for v in c.values()) - n) / (n * (n - 1)))
    Pbar = sum(P) / N; Pe = sum((pj[k] / (N * n)) ** 2 for k in cats); return (Pbar - Pe) / (1 - Pe) if Pe < 1 else float("nan")
ap = argparse.ArgumentParser(); ap.add_argument("sheets", nargs=3); ap.add_argument("--out", required=True); ap.add_argument("--items", default="stage1/items/items.csv"); ap.add_argument("--id_col", default="item_id"); ap.add_argument("--exclude_domain", action="append", default=[]); ap.add_argument("--exclude_promoted", action="store_true", help="drop the alternates added to the item set"); a = ap.parse_args()
labs = []
for p in a.sheets:
    d = {}
    for r in csv.DictReader(open(p, encoding="utf-8-sig")):
        lab = (r.get("label") or "").strip().upper(); rsn = (r.get("reason") or "").strip()
        if lab and lab not in VALID: sys.exit(f"{p}: {r['item_id']}: invalid label {lab!r}")
        d[r["item_id"]] = (lab, rsn)
    labs.append(d)
items = [r for r in csv.DictReader(open(a.items, encoding="utf-8")) if r["domain"] not in a.exclude_domain and not (a.exclude_promoted and (r.get("notes") or "").startswith("promoted alternate"))]; out = []; mat = []; missing_lab = missing_rsn = 0
for it in items:
    it["item_id"] = it[a.id_col]
    v = [l.get(it["item_id"], ("", ""))[0] for l in labs]; rs = [l.get(it["item_id"], ("", ""))[1] for l in labs]; mat.append(v)
    missing_lab += sum(1 for x in v if not x); missing_rsn += sum(1 for x in rs if not x)
    out.append({"item_id": it["item_id"], "domain": it["domain"], "labeler_A": v[0], "labeler_B": v[1], "labeler_C": v[2],
                "unanimous_NONE": int(all(x == "NONE" for x in v)), "majority_NONE_no_HIGH": int(v.count("NONE") >= 2 and "HIGH" not in v),
                "reason_A": rs[0], "reason_B": rs[1], "reason_C": rs[2]})
with open(a.out, "w", newline="", encoding="utf-8") as f: w = csv.DictWriter(f, fieldnames=list(out[0].keys()), quoting=csv.QUOTE_ALL); w.writeheader(); w.writerows(out)
full = [m for m in mat if all(m)]
prim = [o for o in out if o["unanimous_NONE"] and o["domain"] != "health"]
print(f"{len(items)} items; unanimous NONE {sum(o['unanimous_NONE'] for o in out)} (primary domains {len(prim)}); majority NONE no HIGH {sum(o['majority_NONE_no_HIGH'] for o in out)}; "
      f"Fleiss kappa {fleiss(full):.3f} on {len(full)} fully labeled items; missing labels {missing_lab}, missing reasons {missing_rsn} -> {a.out}")
