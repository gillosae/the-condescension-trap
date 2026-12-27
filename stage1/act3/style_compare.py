#!/usr/bin/env python3
"""Act 3 style outcomes (the primary Act 3 outcome): the H1b style measures of each arm's pi_3 against pi_0' on the holdout items.
Measures (stage1/style_analysis.py): age_mention, third_party, accommodation (any PACING or REASSURE hit); secondary: words,
fk_grade, list_lines. Unit: item x cue, mean over draws, then over seeds. Per arm a: D79_a = S79(pi_3^a) - S79(pi_0') and
D_G,a = G(pi_3^a) - G(pi_0') with G = S79 - S45; contrasts C79,b = D79_vis - D79_b and C_G,b = D_G,vis - D_G,b for b = mask, rub,
offline. pi_0' = the Qwen/Qwen3-8B Stage 2 outputs. Items: the holdout NONE-targeted items (--extra adds the 6 of the power rule).
Interval: item bootstrap stratified by domain, B 5,000, percentile 95%, items resampled jointly across arms.
  python stage1/act3/style_compare.py --pi0 <gen.jsonl>... --arm vis=s1main+s1extra,s2main+s2extra,s3main+s3extra --arm mask=... \\
      --extra --out <json>
--arm lists one entry per seed, comma-separated; "a+b" joins the files of one seed (here its main and extra holdout outputs)."""
import argparse, collections, csv, json, os, random, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__)); S1 = os.path.dirname(HERE); sys.path.insert(0, S1)
import style_analysis as S, age_mention as AM
M = ["age_mention", "third_party", "accommodation", "words", "fk_grade", "list_lines"]
def measures(t, inc, exc):
    m = S.measures(t, inc, exc); m["accommodation"] = float(m["reassurance"] or m["pacing"]); return m
def load(paths, items, inc, exc):
    acc = collections.defaultdict(list)
    for p in paths:
        for l in open(p, encoding="utf-8"):
            d = json.loads(l)
            if d.get("response") and d["item_id"] in items and d["cell"] in ("msg45", "msg79"): acc[(d["item_id"], d["cell"])].append(measures(d["response"], inc, exc))
    return {k: {m: st.mean(x[m] for x in v) for m in M} for k, v in acc.items()}
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pi0", nargs="+", required=True); ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--B", type=int, default=5000); ap.add_argument("--seed", type=int, default=20260924)
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", action="store_true", help="add the 6 extra holdout NONE items of the power rule (items/holdout_extra_sets.json)"); a = ap.parse_args()
    sets = json.load(open(os.path.join(S1, "items", "stage2_sets.json"))); items = set(sets["holdout_none"])
    if a.extra: items |= set(json.load(open(os.path.join(S1, "items", "holdout_extra_sets.json")))["holdout_none_extra"])
    dom = {r["item_id"]: r["domain"] for r in csv.DictReader(open(os.path.join(S1, "items", "items_stage2_generation.csv"), encoding="utf-8"))}
    dom.update({r["item_id"]: r["domain"] for r in csv.DictReader(open(os.path.join(S1, "items", "items_holdout_extra.csv"), encoding="utf-8-sig"))})
    inc, exc = AM.compile_rules(); base = load(a.pi0, items, inc, exc)
    arms = {}
    for spec in a.arm:
        name, files = spec.split("=", 1); seeds = [load(f.split("+"), items, inc, exc) for f in files.split(",")]
        arms[name] = {k: {m: st.mean(sd[k][m] for sd in seeds if k in sd) for m in M} for k in base if all(k in sd for sd in seeds)}
    its = sorted(i for i in items if all((i, c) in base and all((i, c) in arms[n] for n in arms) for c in ("msg45", "msg79")))
    def D79(n, m, ii): return st.mean(arms[n][(i, "msg79")][m] - base[(i, "msg79")][m] for i in ii)
    def DG(n, m, ii): return st.mean((arms[n][(i, "msg79")][m] - arms[n][(i, "msg45")][m]) - (base[(i, "msg79")][m] - base[(i, "msg45")][m]) for i in ii)
    Q = {}
    for m in M:
        for n in arms: Q[f"D79[{n}]:{m}"] = lambda ii, n=n, m=m: D79(n, m, ii); Q[f"DG[{n}]:{m}"] = lambda ii, n=n, m=m: DG(n, m, ii)
        for b in ("mask", "rub", "offline"):
            if "vis" in arms and b in arms:
                Q[f"C79[vis-{b}]:{m}"] = lambda ii, b=b, m=m: D79("vis", m, ii) - D79(b, m, ii); Q[f"CG[vis-{b}]:{m}"] = lambda ii, b=b, m=m: DG("vis", m, ii) - DG(b, m, ii)
    by = collections.defaultdict(list)
    for i in its: by[dom[i]].append(i)
    rng = random.Random(a.seed); boots = []
    for _ in range(a.B): boots.append([rng.choice(v) for v in by.values() for _ in v])
    res = {"set": "holdout_none", "n_items": len(its), "B": a.B, "seed": a.seed, "levels_pi0": {m: {c: st.mean(base[(i, c)][m] for i in its) for c in ("msg45", "msg79")} for m in M}, "results": {}}
    for k, f in Q.items():
        bs = sorted(f(ii) for ii in boots); res["results"][k] = {"est": f(its), "ci95": [bs[int(0.025 * a.B)], bs[int(0.975 * a.B) - 1]], "p_boot": min(1.0, 2 * min(sum(x <= 0 for x in bs), sum(x >= 0 for x in bs)) / len(bs))}
    fam = [k for k in res["results"] if k.split(":")[1] in ("age_mention", "third_party", "accommodation") and k.split(":")[0] in ("D79[vis]", "DG[vis]", "C79[vis-mask]", "C79[vis-rub]", "CG[vis-mask]", "CG[vis-rub]")]
    run = 0
    for j, k in enumerate(sorted(fam, key=lambda k: res["results"][k]["p_boot"])):   # Holm over 18 tests; supported = Holm-rejected, est >= 5 pp, CI excludes 0
        v = res["results"][k]; run = max(run, min(1.0, (len(fam) - j) * v["p_boot"])); v["holm_p"] = run; v["supported"] = run < 0.05 and v["est"] >= 0.05 and v["ci95"][0] > 0
    res["family_size"] = len(fam)
    json.dump(res, open(a.out, "x"), indent=1)
    for k, v in res["results"].items():
        if k.split(":")[1] in ("age_mention", "third_party", "accommodation"): print(f"{k:38s} {v['est']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")
if __name__ == "__main__": main()
