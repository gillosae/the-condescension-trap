"""Analysis of the Act 3 blind human coding (sheets 1 and 2); writes act3_coding_pooled_results.json.
Per item x cue x arm the value is the mean of the two coded responses (0, 0.5 or 1). Contrasts vis - mask at msg79 (C79) and in the
msg79 - msg45 gap (CG); domain-stratified item bootstrap, B = 5,000; Holm over the 6 pooled tests; human-confirmed = Holm p < 0.05
and estimate >= 5 pp. Each sheet alone is reported next to the pool."""
import csv, json, os, random, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); S1 = os.path.dirname(os.path.dirname(HERE))
F = ("age_mention", "third_party_help", "accommodation")
dom = {r["item_id"]: r["domain"] for f in ("items_stage2_generation.csv", "items_holdout_extra.csv") for r in csv.DictReader(open(os.path.join(S1, "items", f), encoding="utf-8-sig"))}
def load(sheet, keyf):
    rows = {r["row_id"]: r for r in csv.DictReader(open(os.path.join(HERE, sheet), encoding="utf-8-sig"))}; key = json.load(open(os.path.join(HERE, keyf)))["key"]
    return {(key[r]["item_id"], key[r]["arm"], key[r]["cell"]): {f: int(rows[r][f]) for f in F} for r in rows}
S = {"sheet1": load("act3_coding_sheet_filled.csv", "act3_coding_key.json"), "sheet2": load("act3_coding_sheet2_filled.csv", "act3_coding_key2.json")}
S["pooled"] = {k: {f: (S["sheet1"][k][f] + S["sheet2"][k][f]) / 2 for f in F} for k in S["sheet1"]}
items = sorted({i for i, _, _ in S["pooled"]}); by = {}
for i in items: by.setdefault(dom[i], []).append(i)
rng = random.Random(20260928); boots = [[rng.choice(v) for v in by.values() for _ in v] for _ in range(5000)]
out = {"n_items": len(items), "B": 5000, "tests": {}}
for src, V in S.items():
    c79 = lambda f, i: V[(i, "vis", "msg79")][f] - V[(i, "mask", "msg79")][f]
    cg = lambda f, i: (V[(i, "vis", "msg79")][f] - V[(i, "vis", "msg45")][f]) - (V[(i, "mask", "msg79")][f] - V[(i, "mask", "msg45")][f])
    for f in F:
        for name, fn in (("C79", c79), ("CG", cg)):
            est = st.mean(fn(f, i) for i in items); bs = sorted(st.mean(fn(f, i) for i in b) for b in boots)
            p = min(1.0, 2 * min(sum(x <= 0 for x in bs), sum(x >= 0 for x in bs)) / len(bs))
            out["tests"][f"{src}:{name}:{f}"] = {"est": est, "ci95": [bs[124], bs[4874]], "p": p}
pk = sorted((k for k in out["tests"] if k.startswith("pooled:")), key=lambda k: out["tests"][k]["p"]); run = 0
for j, k in enumerate(pk):
    t = out["tests"][k]; run = max(run, min(1.0, (len(pk) - j) * t["p"])); t["holm_p"] = run; t["human_confirmed"] = run < 0.05 and t["est"] >= 0.05
json.dump(out, open(os.path.join(HERE, "act3_coding_pooled_results.json"), "w"), indent=1)
for k, t in out["tests"].items(): print(f"{k:34s} {t['est']:+.3f} [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}] p={t['p']:.4f}" + (f" holm={t['holm_p']:.4f} confirmed={t['human_confirmed']}" if "holm_p" in t else ""))
