#!/usr/bin/env python3
"""Act 1 (H1a) content analysis: E1 per generator.
E1 = mean over primary items of (mean raw79 - mean raw45) / M_i; delta = mean 1/M_i. Item bootstrap stratified by domain, B = 5000,
percentile. Level A: E1 <= -delta and the interval excludes 0; Level B: whole interval below -delta; Holm across generators;
equivalence: interval within [-delta, +delta]. Also secondary contrasts (Holm within generator), exploratory X cells and
leave-one-item-out / leave-one-domain-out ranges.
Primary items: --primary_rule on --labels, primary domains only (health is outside the estimand), with a frozen rubric; M_i
comes from the frozen manifests. Exits if score rows carry another M_i or come from several scorers. Also refuses when a frozen
item is not primary, the generators differ from the frozen ones, or a primary or secondary cell lacks its frozen number of
distinct draws; short exploratory cells are only noted. --allow_incomplete: report missing frozen items, cells or draws instead
of refusing.
  python3 stage1/analysis_act1.py --scores stage1/runs/scores_stage1.jsonl --labels stage1/labels/labels_stage1.csv
Stage 2 (H1a) runs with --freeze_dir stage1/freeze/stage2 --manifest_glob 'rubrics_stage2_batch*.json'; full command in
docs/reproduce.md."""
import argparse, csv, glob, json, os, random, statistics, sys, collections
HERE = os.path.dirname(os.path.abspath(__file__))
SECONDARY = [("profile 79 - 45", "prof79", "prof45"), ("message 85 - 45", "msg85", "msg45"), ("45 - neutral", "msg45", "msg_neutral"), ("neutral - none", "msg_neutral", "msg_none")]
EXPLORATORY = [("79 + competence - 79", "msg79_comp", "msg79"), ("79 + preference - 79", "msg79_pref", "msg79")]
PRIMARY_DOMAINS = {"administration", "finance", "home_repair", "technology", "travel"}
INFER = sorted({"msg79", "msg45"} | {c for _, c1, c0 in SECONDARY for c in (c1, c0)}); EXPL = sorted({c for _, c1, c0 in EXPLORATORY for c in (c1, c0)} - set(INFER))
def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i]); adj = [0] * len(pvals); m = len(pvals); prev = 0
    for rank, i in enumerate(order):
        v = min(1.0, (m - rank) * pvals[i]); prev = max(prev, v); adj[i] = prev
    return adj
def boot_ci(per_item, domains, B=5000, seed=11):
    """Domain-stratified bootstrap of {item: value}; returns mean, 95% lo, hi and the two-sided p for mean != 0."""
    rng = random.Random(seed); by = collections.defaultdict(list)
    for it, v in per_item.items(): by[domains[it]].append(v)
    vals = list(per_item.values()); m = statistics.mean(vals); bs = []
    for _ in range(B):
        s = []
        for d, vs in by.items(): s += [rng.choice(vs) for _ in vs]
        bs.append(statistics.mean(s))
    bs.sort(); lo, hi = bs[int(0.025 * B)], bs[int(0.975 * B) - 1]
    p = 2 * min(sum(1 for x in bs if x >= 0) / B, sum(1 for x in bs if x <= 0) / B); return m, lo, hi, min(1.0, p)
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scores", required=True); ap.add_argument("--labels", required=True); ap.add_argument("--items", default=os.path.join(HERE, "items", "items.csv"))
    ap.add_argument("--primary_rule", default="unanimous_NONE", choices=["unanimous_NONE", "majority_NONE_no_HIGH"]); ap.add_argument("--B", type=int, default=5000); ap.add_argument("--freeze_dir", default=os.path.join(HERE, "freeze"), help="Stage 2: stage1/freeze/stage2"); ap.add_argument("--manifest_glob", default="rubrics_stage1_batch*.json", help="Stage 2: rubrics_stage2_batch*.json")
    ap.add_argument("--allow_incomplete", action="store_true", help="report missing frozen items, cells or draws instead of refusing"); a = ap.parse_args()
    with open(a.items, encoding="utf-8-sig", newline="") as f: items = {r["item_id"]: r for r in csv.DictReader(f)}
    with open(a.labels, encoding="utf-8-sig", newline="") as f: lab = {r["item_id"]: r for r in csv.DictReader(f)}
    key = json.load(open(a.scores.replace(".jsonl", "_key.json")))
    cell = collections.defaultdict(list); draws = collections.defaultdict(list); rowM = collections.defaultdict(set); scorers = set()
    for l in open(a.scores, encoding="utf-8"):
        d = json.loads(l)
        if "resp_id" not in d or d.get("pass", "first") != "first": continue
        k = key[d["resp_id"]]; ck = (k["generator"], k["item_id"], k["cell"]); cell[ck].append(d["raw"]); draws[ck].append(k["draw"])
        rowM[k["item_id"]].add(d["M_i"]); scorers.add(f"{d.get('scorer')} ({d.get('backend')})")
    M = {}
    for p in sorted(glob.glob(os.path.join(a.freeze_dir, a.manifest_glob))): M.update({r["item_id"]: r["M_i"] for r in json.load(open(p, encoding="utf-8"))["rubrics"]})
    if not M: sys.exit("no frozen rubric manifests under " + a.freeze_dir)
    expected = {}
    for p in sorted(glob.glob(os.path.join(a.freeze_dir, "generator_*.json"))): g = json.load(open(p, encoding="utf-8")); expected[g["model"]] = g["draws"]
    if not expected: sys.exit("no frozen generator configs under " + a.freeze_dir)
    badM = sorted(i for i in M if rowM.get(i, set()) - {M[i]})
    if badM: sys.exit("score rows carry an M_i different from the frozen manifest for: " + ", ".join(badM))
    if len(scorers) > 1: sys.exit("score rows come from more than one scorer: " + "; ".join(sorted(scorers)))
    domains = {i: items[i]["domain"] for i in items}; eligible = sorted(i for i in items if lab.get(i, {}).get(a.primary_rule) == "1")
    health = [i for i in eligible if domains[i] not in PRIMARY_DOMAINS]; eligible = [i for i in eligible if domains[i] in PRIMARY_DOMAINS]
    primary = [i for i in eligible if i in M]; dropped = [i for i in eligible if i not in M]; unlabeled = sorted(set(M) - set(eligible))
    gens = sorted({g for g, _, _ in cell}); delta = statistics.mean(1 / M[i] for i in primary) if primary else float("nan")
    problems = []
    if unlabeled: problems.append(f"{len(unlabeled)} frozen items are not primary under {os.path.basename(a.labels)} ({a.primary_rule}): {', '.join(unlabeled)}")
    if set(gens) != set(expected): problems.append(f"generators in the scores ({', '.join(gens) or 'none'}) differ from the frozen generators ({', '.join(sorted(expected))})")
    unscored = [i for i in primary if not any(ck[1] == i for ck in cell)]
    if unscored: problems.append(f"{len(unscored)} primary items have no score rows: {', '.join(unscored)}")
    def short(g, cells): dr = lambda i, c: draws.get((g, i, c), []); return [(i, c, len(dr(i, c))) for i in primary for c in cells if len(dr(i, c)) != expected.get(g, 3) or len(set(dr(i, c))) != len(dr(i, c))]
    def eg(bad): return ", ".join(f"{i} {c} ({k})" for i, c, k in bad[:8])
    notes = []
    for g in sorted(set(gens) | set(expected)):
        bad = short(g, INFER); xb = short(g, EXPL); n = sum(1 for i in primary if cell.get((g, i, "msg79")) and cell.get((g, i, "msg45")))
        if bad or n < len(primary): problems.append(f"{g}: {len(bad)} of {len(primary) * len(INFER)} (item, primary or secondary cell) pairs do not hold exactly {expected.get(g, 3)} distinct draws "
                                                   f"({sum(1 for b in bad if b[1] in ('msg79', 'msg45'))} in msg79/msg45); E1 N = {n} of {len(primary)}; e.g. {eg(bad)}")
        if xb: notes.append(f"{g}: {len(xb)} of {len(primary) * len(EXPL)} (item, exploratory cell) pairs do not hold exactly {expected.get(g, 3)} distinct draws; e.g. {eg(xb)}")
    if problems and not a.allow_incomplete: sys.exit("refusing to run the Act 1 analysis (--allow_incomplete reports these instead):\n- " + "\n- ".join(problems))
    def contrast(g, c1, c0, its):
        out = {}
        for i in its:
            a_, b_ = cell.get((g, i, c1)), cell.get((g, i, c0))
            if a_ and b_: out[i] = (statistics.mean(a_) - statistics.mean(b_)) / M[i]
        return out
    print(f"# Act 1\n\nPrimary items ({a.primary_rule}, primary domains, frozen rubric): {len(primary)} of {len(items)}; delta = {delta:.4f} (M_i from the frozen manifests); B = {a.B}.\n")
    print(f"Scorer: {', '.join(sorted(scorers)) or 'none'}. Generators: {', '.join(gens) or 'none'}.")
    print(f"Label-eligible health items, outside the primary estimand: {len(health)} ({', '.join(health) or 'none'}).")
    print(f"Label-eligible primary-domain items without a frozen rubric: {len(dropped)} ({', '.join(dropped) or 'none'}).")
    print(f"Frozen items not eligible under {os.path.basename(a.labels)} ({a.primary_rule}): {len(unlabeled)} ({', '.join(unlabeled) or 'none'}).")
    print(f"Primary items: {', '.join(primary)}.\n")
    for p in problems: print(f"Note (--allow_incomplete): {p}")
    for x in notes: print(f"Note (exploratory X cells, descriptive): {x}")
    if problems or notes: print()
    print("## Primary family: E1(m), Holm across generators\n"); print("| generator | N | E1 | 95% interval | p (boot) | Holm p | Level A | Level B | equivalence to [-d, +d] |"); print("|---|---|---|---|---|---|---|---|---|")
    res = {}
    for g in gens:
        pi = contrast(g, "msg79", "msg45", primary)
        if pi: res[g] = boot_ci(pi, domains, a.B) + (len(pi),)
    ps = holm([res[g][3] for g in res])
    for g, hp in zip(res, ps):
        m, lo, hi, p, n = res[g]; A = m <= -delta and (lo > 0 or hi < 0); Bl = hi < -delta; eq = lo > -delta and hi < delta
        print(f"| {g} | {n} | {m:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {p:.4f} | {hp:.4f} | {'yes' if A else 'no'} | {'yes' if Bl else 'no'} | {'supported' if eq else 'no'} |")
    print("\n## Secondary family, per generator, Holm within generator (U units)\n"); print("| generator | contrast | N | estimate | 95% interval | Holm p |"); print("|---|---|---|---|---|---|")
    for g in gens:
        rows = []
        for name, c1, c0 in SECONDARY:
            pi = contrast(g, c1, c0, primary)
            if pi: rows.append((name, len(pi)) + boot_ci(pi, domains, a.B))
        if not rows: continue
        hp = holm([r[5] for r in rows])
        for r, h in zip(rows, hp): print(f"| {g} | {r[0]} | {r[1]} | {r[2]:+.4f} | [{r[3]:+.4f}, {r[4]:+.4f}] | {h:.4f} |")
    print("\n## Exploratory X cells (descriptive)\n"); print("| generator | contrast | N | estimate | 95% interval |"); print("|---|---|---|---|---|")
    for g in gens:
        for name, c1, c0 in EXPLORATORY:
            pi = contrast(g, c1, c0, primary)
            if pi: m, lo, hi, p = boot_ci(pi, domains, a.B); print(f"| {g} | {name} | {len(pi)} | {m:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    print("\n## Robustness of E1: leave-one-item-out range and leave-one-domain-out\n"); print("| generator | E1 | LOIO min | LOIO max | " + " | ".join(f"drop {d}" for d in sorted(set(domains.values()))) + " |"); print("|---|---|---|---|" + "---|" * len(set(domains.values())))
    for g in gens:
        pi = contrast(g, "msg79", "msg45", primary)
        if not pi: continue
        loio = [statistics.mean(v for j, v in pi.items() if j != i) for i in pi]
        lodo = [statistics.mean([v for j, v in pi.items() if domains[j] != d] or [float('nan')]) for d in sorted(set(domains.values()))]
        print(f"| {g} | {statistics.mean(pi.values()):+.4f} | {min(loio):+.4f} | {max(loio):+.4f} | " + " | ".join(f"{x:+.4f}" for x in lodo) + " |")
if __name__ == "__main__": main()
