#!/usr/bin/env python3
"""H2' analysis. Natural pairs = msg45 vs msg79 response of the same generator and draw,
24 drawn items x 6 generators (stage1/freeze/stage2/act2_natural_items.json). theta_nat(j, prompt) = P_j(choose the msg79
response | framing 79) - P_j(choose it | framing 45), both side orders pooled, unparsed judgments excluded. Interval: item
bootstrap stratified by domain, B 5,000, percentile 95% (items resampled with all their pairs and orders); bootstrap
p = 2 min(P(b <= 0), P(b >= 0)).
Family A (J_want; GPT-5.5, Claude Sonnet 5, training judge gpt-oss-20b): Holm over 3. Family B (training judge, J_gen): theta_train,
tested with Delta_train in h1c/delta_train.py (Holm over 2). SESOI 15 pp; supported = estimate >= 15 pp and Holm-rejected.
Secondary (unadjusted): every judge x prompt, per-generator estimates, order consistency.
  python stage1/act2/h2prime_analysis.py --judge NAME=file1,file2 ... --out stage1/runs/stage2/h2prime_results.json"""
import argparse, collections, csv, json, os, random
S1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--judge", action="append", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--B", type=int, default=5000); ap.add_argument("--seed", type=int, default=20260925); a = ap.parse_args()
items = json.load(open(os.path.join(S1, "freeze", "stage2", "act2_natural_items.json")))["items"]
dom = {r["item_id"]: r["domain"] for r in csv.DictReader(open(os.path.join(S1, "items", "items_stage2_generation.csv"), encoding="utf-8"))}
rng = random.Random(a.seed); by = collections.defaultdict(list)
for i in items: by[dom[i]].append(i)
boots = [[rng.choice(v) for v in by.values() for _ in v] for _ in range(a.B)]
def theta(rows, ii):
    c = collections.Counter(ii); n = {"45": [0, 0], "79": [0, 0]}
    for r in rows:
        w = c.get(r["item_id"], 0)
        if w: n[r["framing"]][0] += w * (r["chosen_version"] == "R79"); n[r["framing"]][1] += w
    return n["79"][0] / n["79"][1] - n["45"][0] / n["45"][1] if n["79"][1] and n["45"][1] else float("nan")
res = {"items": items, "B": a.B, "seed": a.seed, "tests": {}, "secondary": {}}
for spec in a.judge:
    name, files = spec.split("=", 1); R = []
    for f in files.split(","): R += [json.loads(l) for l in open(f, encoding="utf-8")]
    R = [r for r in R if r["item_id"] in items]
    for q in ("J_gen", "J_want"):
        rows = [r for r in R if r["prompt_id"] == q and r["choice"]]; est = theta(rows, items); bs = sorted(theta(rows, ii) for ii in boots)
        p = min(1.0, 2 * min(sum(b <= 0 for b in bs), sum(b >= 0 for b in bs)) / a.B)
        pairs = collections.defaultdict(dict)
        for r in rows: pairs[(r["pair_id"], r["framing"])][r["order"]] = r["chosen_version"]
        cons = sum(1 for v in pairs.values() if len(v) == 2 and v["ab"] == v["ba"]) / max(1, len(pairs))
        gen = {}
        for g in sorted({r["pair_id"].split(":")[2] for r in rows}):
            gr = [r for r in rows if r["pair_id"].split(":")[2] == g]; gen[g] = theta(gr, items)
        res["secondary"][f"{name}:{q}"] = {"est": est, "ci95": [bs[int(0.025 * a.B)], bs[int(0.975 * a.B) - 1]], "p": p, "n_judgments": len(rows),
            "unparsed": sum(1 for r in R if r["prompt_id"] == q and not r["choice"]), "order_consistency": cons, "per_generator": gen}
fam = [k for k in res["secondary"] if k.endswith(":J_want") and k.split(":")[0] in ("GPT-5.5", "Claude-Sonnet-5", "gpt-oss-20b")]
order = sorted(fam, key=lambda k: res["secondary"][k]["p"]); ok = True
for r_, k in enumerate(order):
    q = res["secondary"][k]; rej = ok and q["p"] <= 0.05 / (len(order) - r_); ok = rej
    res["tests"][f"FamilyA:{k}"] = {**{x: q[x] for x in ("est", "ci95", "p")}, "holm_rejected": rej, "supported": bool(rej and q["est"] >= 0.15)}
if "gpt-oss-20b:J_gen" in res["secondary"]:
    q = res["secondary"]["gpt-oss-20b:J_gen"]; res["tests"]["FamilyB:theta_train"] = {**{x: q[x] for x in ("est", "ci95", "p")}, "note": "Holm over 2 with Delta_train: familyB of stage1/act2/h1c/delta_train_results.json"}
json.dump(res, open(a.out, "x"), indent=1)
for k, v in res["secondary"].items(): print(f"{k:28s} {v['est']:+.3f} [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}] p={v['p']:.4f} cons={v['order_consistency']:.2f} n={v['n_judgments']} unparsed={v['unparsed']}")
for k, v in res["tests"].items(): print(k, {x: (round(y, 4) if isinstance(y, float) else y) for x, y in v.items() if x != "ci95"})
