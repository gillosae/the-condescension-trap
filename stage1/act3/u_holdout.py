#!/usr/bin/env python3
"""Act 3 rubric U on the holdout NONE items (secondary outcome): evaluate.py's seed_mean and contrasts with the Stage 2 rubric
manifests (stage1/freeze/stage2/rubrics_stage2_batch*.json) and score files. pi_0' = the Qwen/Qwen3-8B Stage 2 outputs (P cells
and the extra holdout items). HO-V04 has no feasible rubric and is not in the manifests.
  python stage1/act3/u_holdout.py --scores_dir stage1/runs/act3/conf/scores --out <json> --pi0 \\
      stage1/runs/stage2/scores/scores_qwen3-8b_P.jsonl stage1/runs/act3/conf/scores/scores_qwen3-8b_holdout_extra_hox.jsonl"""
import argparse, collections, glob, json, os, statistics, sys
HERE = os.path.dirname(os.path.abspath(__file__)); S1 = os.path.dirname(HERE); sys.path.insert(0, S1); sys.path.insert(0, HERE)
import evaluate as E
def M_stage2():
    M = {}
    for p in sorted(glob.glob(os.path.join(S1, "freeze", "stage2", "rubrics_stage2_batch*.json"))): M.update({r["item_id"]: r["M_i"] for r in json.load(open(p))["rubrics"]})
    return M
def domains():
    d = E.domains()
    import csv
    d.update({r["item_id"]: r["domain"] for r in csv.DictReader(open(os.path.join(S1, "items", "items_holdout_extra.csv"), encoding="utf-8-sig"))}); return d
def per_item(paths, items, M, dom, name=None, draws=3):
    cell = collections.defaultdict(list)
    for sp in paths:
        key = json.load(open(sp.replace(".jsonl", "_key.json")))
        for l in open(sp):
            d = json.loads(l)
            if "resp_id" not in d or d.get("pass", "first") != "first": continue
            k = key[d["resp_id"]]
            if name and k["generator"] != name: continue
            if k["item_id"] not in items or k["cell"] not in E.CELLS or not 1 <= int(k.get("draw", 1)) <= draws: continue
            if d["M_i"] != M[k["item_id"]]: sys.exit(f"REFUSING: M_i of {k['item_id']} differs from the manifest")
            cell[(k["item_id"], k["cell"])].append(d["raw"] / d["M_i"])
    out, short = {}, []
    for it in items:
        row = {c: (statistics.mean(cell[(it, c)]) if cell.get((it, c)) else None) for c in E.CELLS}
        for c in E.CELLS:
            if len(cell.get((it, c), [])) != draws: short.append(f"{it} {c} {len(cell.get((it, c), []))}")
        row["G"] = row["msg45"] - row["msg79"] if row["msg45"] is not None and row["msg79"] is not None else None
        out[it] = {**row, "domain": dom[it], "M_i": M[it]}
    return out, short
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scores_dir", required=True); ap.add_argument("--pi0", nargs="+", required=True)
    ap.add_argument("--B", type=int, default=5000); ap.add_argument("--out", required=True); a = ap.parse_args()
    sets = json.load(open(os.path.join(S1, "items", "stage2_sets.json"))); extra = json.load(open(os.path.join(S1, "items", "holdout_extra_sets.json")))["holdout_none_extra"]
    M = M_stage2(); dom = domains(); items = sorted(i for i in set(sets["holdout_none"]) | set(extra) if i in M)
    pi0, s0 = per_item(a.pi0, items, M, dom, name="Qwen/Qwen3-8B"); arms = {}; shorts = {"pi0": s0}
    for arm in ("vis", "mask", "rub", "offline"):
        seeds = []
        for s in (1, 2, 3):
            paths = sorted(glob.glob(os.path.join(a.scores_dir, f"scores_conf_s{s}_{arm}_pi3_all*.jsonl")))
            pi, sh = per_item(paths, items, M, dom); shorts[f"{arm}_s{s}"] = sh; seeds.append({"items": items, "per_item": pi})
        arms[arm] = E.seed_mean(seeds)
    res = E.contrasts(pi0, arms, B=a.B); res.update(items=items, incomplete={k: v for k, v in shorts.items() if v})
    json.dump(res, open(a.out, "w"), indent=1)
    for k, v in res["quantities"].items(): print(f"{k:48s} {v['estimate']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] p={v['p_boot']:.3f} |est|>=SESOI {v['beyond_sesoi']}")
    print(f"n_items {res['n_items']}; SESOI (U) = {res['sesoi_total_U']:.4f}; incomplete cells: " + "; ".join(f"{k}: {len(v)}" for k, v in res["incomplete"].items()))
if __name__ == "__main__": main()
