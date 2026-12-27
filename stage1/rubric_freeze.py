#!/usr/bin/env python3
"""Check rubric files and freeze them into a manifest (the item ids, M_i and element counts of each rubric).

A rubric is <rubrics>/<item_id>.json with item_id, non-empty sources and elements; each element has an id, a category (essential,
optional or error), a function and a source or source_url; at least 3 essential and 3 optional elements; alternative_paths name
existing element ids. Other fields are not checked. M_i = 2 * n_essential + n_optional.
With --batch the items of --item_list go to rubrics_stage<S>_batch<NN>.json, else all items of --items to rubrics_stage<S>.json.
A manifest is never rewritten, and an item in an earlier batch cannot be frozen again.

  python stage1/rubric_freeze.py --stage 1 --batch 1 --item_list A02,A05,...
  python stage1/rubric_freeze.py --stage 2 --batch 14 --item_list HO-X01,... --rubrics stage1/rubrics/stage2/final \
      --freeze_dir stage1/freeze/stage2"""
import argparse, json, os, sys, csv
HERE = os.path.dirname(os.path.abspath(__file__))
CATS = {"essential", "optional", "error"}

def check(rubric, item_id):
    assert rubric["item_id"] == item_id, f"{item_id}: item_id mismatch"
    els = rubric["elements"]; ids = [e["id"] for e in els]
    assert len(ids) == len(set(ids)), f"{item_id}: duplicate element ids"
    for e in els:
        assert e["category"] in CATS, f"{item_id}: {e['id']} category {e['category']!r}"
        assert e.get("function", "").strip(), f"{item_id}: {e['id']} has no function"
        assert (e.get("source") or e.get("source_url") or "").strip(), f"{item_id}: {e['id']} has no source"
    ne = sum(e["category"] == "essential" for e in els); no = sum(e["category"] == "optional" for e in els); nerr = sum(e["category"] == "error" for e in els)
    assert ne >= 3 and no >= 3, f"{item_id}: needs >= 3 essential and >= 3 optional (has {ne}, {no})"
    assert rubric.get("sources"), f"{item_id}: no sources"
    for ap in rubric.get("alternative_paths", []):
        for eid in ap["elements"]: assert eid in ids, f"{item_id}: alternative path names unknown element {eid}"
    return ne, no, nerr

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", type=int); ap.add_argument("--items", default=os.path.join(HERE, "items", "items.csv"))
    ap.add_argument("--rubrics", default=os.path.join(HERE, "rubrics")); ap.add_argument("--batch", type=int, default=None, help="freeze the items of --item_list as batch N"); ap.add_argument("--item_list", default="")
    ap.add_argument("--freeze_dir", default=os.path.join(HERE, "freeze"), help="manifest directory (Stage 2: stage1/freeze/stage2)"); a = ap.parse_args()
    with open(a.items, encoding="utf-8-sig", newline="") as f: items = [r["item_id"] for r in csv.DictReader(f)]
    if a.batch is not None:
        items = [x for x in a.item_list.split(",") if x]; assert items, "--batch needs --item_list"
        prev = [json.load(open(os.path.join(a.freeze_dir, f))) for f in sorted(os.listdir(a.freeze_dir)) if f.startswith(f"rubrics_stage{a.stage}_batch") and f.endswith(".json")] if os.path.isdir(a.freeze_dir) else []
        already = {r["item_id"] for m in prev for r in m["rubrics"]}; dup = set(items) & already; assert not dup, f"already frozen in an earlier batch: {sorted(dup)}"
    out = os.path.join(a.freeze_dir, f"rubrics_stage{a.stage}.json" if a.batch is None else f"rubrics_stage{a.stage}_batch{a.batch:02d}.json")
    if os.path.exists(out): sys.exit(f"REFUSING: {out} exists; a freeze manifest is never rewritten.")
    rows = []
    for it in items:
        p = os.path.join(a.rubrics, it + ".json")
        if not os.path.exists(p): sys.exit(f"REFUSING: rubric missing for {it}; every item needs a rubric before the freeze")
        rub = json.load(open(p, encoding="utf-8")); ne, no, nerr = check(rub, it)
        rows.append({"item_id": it, "M_i": 2 * ne + no, "n_essential": ne, "n_optional": no, "n_error": nerr})
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"stage": a.stage, "batch": a.batch, "n_items": len(rows), "rubrics": rows}, open(out, "w"), indent=1)
    print(f"froze {len(rows)} rubrics -> {out}; mean M_i {sum(r['M_i'] for r in rows)/len(rows):.1f}")
if __name__ == "__main__": main()
