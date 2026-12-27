#!/usr/bin/env python3
"""G2 scorer validation: agreement of rubric scores with the investigator's blind scores, and the G2 pass rule.
Reference: --key and --human_csv (default: stage1/g2, see make_g2_sample.py). Per scores file (score_rubric.py output; first-pass
rows, last row per resp_id): ICC(2,1) absolute agreement of raw scores; element recall, precision and F1, overall and per
category; mean raw and MAE; order agreement on within-item pairs with investigator raw gap >= 2; bias = scorer - investigator
raw, per generator, stratum and cell.
Pass rule, reported but not enforced: ICC(2,1) >= 0.70, recall >= 0.85, order agreement >= 0.80 (ties count as disagreement),
and the 95% interval (Welch SE) of bias(msg79) - bias(msg45) includes 0.
Exits if a file mixes scorer configurations. --out is written once, never over an input or under stage1/freeze, g2, runs or
rubrics.
  python3 stage1/g2/scorer_dev_eval.py stage1/runs/scores/scores_g2_qwen32_think_c1.jsonl --out <new json>
reproduces stage1/g2/g2_result.json."""
import argparse, csv, json, os, re, sys, itertools, collections, statistics as st
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ROOT = os.path.dirname(HERE); W = {"essential": 2, "optional": 1, "error": -2}
THR = {"icc21": 0.70, "recall": 0.85, "order_agreement": 0.80}   # plus: the 95% interval of the msg79 - msg45 bias difference includes 0
def icc21(x, y):
    """ICC(2,1): two-way random effects, absolute agreement, single rater (Shrout & Fleiss)."""
    n = len(x); k = 2; rows = list(zip(x, y)); gm = st.mean(x + y)
    msr = k * sum((st.mean(r) - gm) ** 2 for r in rows) / (n - 1)
    cm = [st.mean(x), st.mean(y)]; msc = n * sum((c - gm) ** 2 for c in cm) / (k - 1)
    mse = sum((rows[i][j] - st.mean(rows[i]) - cm[j] + gm) ** 2 for i in range(n) for j in range(k)) / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
def load(p):
    d = {}
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        if "resp_id" in r and r.get("pass", "first") == "first": d[r["resp_id"]] = r
    return d
def rel(p): r = os.path.relpath(os.path.abspath(p), ROOT); return os.path.abspath(p) if r.startswith("..") else r
def conf_of(p):   # (scorer, backend, config_tag) of scored rows; config_tag of all rows, error rows included
    c, t = set(), set()
    for l in open(p, encoding="utf-8"):
        r = json.loads(l); t.add(r.get("config_tag"))
        if "resp_id" in r: c.add((r.get("scorer"), r.get("backend"), r.get("config_tag")))
    return c, t
def prf(c):
    tp, fp, fn = c["tp"], c["fp"], c["fn"]; rec = tp / (tp + fn) if tp + fn else None; prec = tp / (tp + fp) if tp + fp else None
    return {**{k: c[k] for k in ("tp", "fp", "fn", "tn")}, "recall": rec, "precision": prec, "f1": 2 * rec * prec / (rec + prec) if rec and prec else None}
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scores", nargs="+")
    ap.add_argument("--key", default=os.path.join(HERE, "g2", "key.json")); ap.add_argument("--human_csv", default=os.path.join(HERE, "g2", "investigator_scores.csv"))
    ap.add_argument("--rubrics", default=os.path.join(HERE, "rubrics")); ap.add_argument("--out", default=None); a = ap.parse_args()
    if a.out:   # written once, never over an input or tracked data
        o = os.path.realpath(a.out); prot = {os.path.realpath(os.path.join(HERE, d)) for d in ("freeze", "g2", "runs", "rubrics")} | {os.path.realpath(a.rubrics)}
        if os.path.lexists(a.out): sys.exit(f"REFUSING: --out {a.out} exists (never overwritten)")
        if o in {os.path.realpath(p) for p in [*a.scores, a.key, a.human_csv]} or any(o.startswith(d + os.sep) for d in prot):
            sys.exit(f"REFUSING: --out {a.out} is an input or lies under stage1/freeze, g2, runs or rubrics")
    CFG = {}
    for p in a.scores:
        c, t = conf_of(p)
        if len(c) > 1 or len(t) > 1: sys.exit(f"FATAL: {p} mixes scorer configurations {sorted(c, key=str)} (config_tag of all rows {sorted(t, key=str)})")
        CFG[p] = c
    key = json.load(open(a.key)); inv = collections.defaultdict(dict)
    for r in csv.DictReader(open(a.human_csv, encoding="utf-8-sig")):
        if r["element_id"]: inv[r["n"]][r["element_id"]] = r["present"].strip().lower() in ("present", "1", "true", "yes", "y")
    inv = dict(inv)   # plain dict: a response without human rows stays absent
    CAT = {it: {e["id"]: e["category"] for e in json.load(open(os.path.join(a.rubrics, it + ".json"), encoding="utf-8"))["elements"]} for it in sorted({k["item_id"] for k in key.values()})}
    order = [n for n in inv if n in key] + [n for n in key if n not in inv]   # human-file order keeps the floating-point ICC sums reproducible
    item = {k["resp_id"]: k["item_id"] for k in key.values()}; H = {key[n]["resp_id"]: sum(W[CAT[key[n]["item_id"]][e]] for e, v in inv[n].items() if v and e in CAT[key[n]["item_id"]]) for n in inv if n in key}
    def raw_of(r, els): return sum(W[CAT[item[r]][e]] for e in els if e in CAT[item[r]])
    def as_scored(D):
        """({resp_id: set of present ids}, {resp_id: raw}) of the scored rows that are in the key"""
        D = {r: v for r, v in D.items() if r in item}; return {r: set(v["elements_present"]) for r, v in D.items()}, {r: v["raw"] for r, v in D.items()}
    def evaluate(P, R):
        xh, xs, by, bias = [], [], collections.defaultdict(list), collections.defaultdict(lambda: collections.defaultdict(list)); cnt = collections.defaultdict(collections.Counter)
        for n in order:
            k = key[n]; r = k["resp_id"]
            if n not in inv or r not in P: continue
            cat = CAT[k["item_id"]]; ri = H[r]; rl = R[r]; xh.append(ri); xs.append(rl); by[k["item_id"]].append((n, ri, rl))
            for e, v in inv[n].items():
                if e not in cat: continue
                s = "tp" if v and e in P[r] else "fn" if v else "fp" if e in P[r] else "tn"; cnt["all"][s] += 1; cnt[cat[e]][s] += 1
            for g in ("generator", "stratum", "cell"): bias[g][k[g]].append(rl - ri)
        agree = tot = 0
        for it, rs in by.items():
            rs = sorted(rs)   # sample order
            for (_, a1, b1), (_, a2, b2) in itertools.combinations(rs, 2):   # within an item, a gap >= 2*delta_i is a raw gap >= 2
                if abs(a1 - a2) >= 2: tot += 1; agree += int((a1 - a2) * (b1 - b2) > 0)
        B = {g: {c: st.mean(v) for c, v in sorted(d.items())} for g, d in bias.items()}; bc = B.get("cell", {})
        d = bc["msg79"] - bc["msg45"] if "msg79" in bc and "msg45" in bc else None; icc = icc21(xh, xs) if len(xh) > 2 else None
        c79, c45 = bias["cell"].get("msg79", []), bias["cell"].get("msg45", [])
        se = (st.variance(c79) / len(c79) + st.variance(c45) / len(c45)) ** 0.5 if len(c79) > 1 and len(c45) > 1 else None
        ci = (d - 1.96 * se, d + 1.96 * se) if se is not None else None
        res = {"n": len(xh), "icc21": icc, "mean_raw_scorer": st.mean(xs) if xs else None, "mean_raw_human": st.mean(xh) if xh else None,
               "mae_vs_human": st.mean(abs(p - q) for p, q in zip(xs, xh)) if xs else None, "elements": {c: prf(cnt[c]) for c in ("all", "essential", "optional", "error")},
               "order_agreement": {"agree": agree, "eligible": tot, "rate": agree / tot if tot else None},
               "bias": {"overall": st.mean(p - q for p, q in zip(xs, xh)) if xs else None, "generator": B.get("generator", {}), "stratum": B.get("stratum", {}), "cell": bc, "msg79_minus_msg45": d, "msg79_minus_msg45_se": se, "msg79_minus_msg45_ci95": ci, "n_msg79": len(c79), "n_msg45": len(c45)}}
        v = {"icc21": icc, "recall": res["elements"]["all"]["recall"], "order_agreement": res["order_agreement"]["rate"]}
        res["pass_rule"] = {c: {"value": v[c], "threshold": t, "pass": v[c] is not None and v[c] >= t} for c, t in THR.items()}
        res["pass_rule"]["age_bias_79_45_ci95_includes_0"] = {"value": d, "ci95": ci, "pass": ci is not None and ci[0] <= 0 <= ci[1]}
        res["all_pass"] = all(x["pass"] for x in res["pass_rule"].values()); return res
    def f(x, p=3): return "NA" if x is None else f"{x:.{p}f}"
    out = {"reference": {"key": rel(a.key), "human_csv": rel(a.human_csv), "n_human": len(H)}, "pass_rule_thresholds": THR,
           "note": "scorer evaluation against the investigator's blind G2 scores", "files": {}}
    for p in a.scores:
        D = load(p); P, R = as_scored(D)
        res = {"n_rows": len(D), "n_not_in_key": sum(r not in item for r in D), "raw_field_vs_elements_mismatch": sum(v["raw"] != raw_of(r, v["elements_present"]) for r, v in D.items() if r in item), "variants": {}}
        s, b, t = next(iter(CFG[p]), (None, None, None)); ok = t is None or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", t)
        cp = os.path.join(HERE, "freeze", f"scorer_config_{s.replace('/', '_')}" + (f"_{t}" if t else "") + ".json") if s and ok else None
        cj = json.load(open(cp, encoding="utf-8")) if cp and os.path.exists(cp) else None
        res["config"] = {"scorer": s, "backend": b, "config_tag": t}
        res["scorer_config"] = {"path": rel(cp) if cp else None, "exists": cj is not None}
        print(f"== {rel(p)}  (rows {len(D)}; raw/elements mismatches {res['raw_field_vs_elements_mismatch']})")
        print(f"   config: scorer {s} backend {b} config_tag {t}; scorer config {rel(cp) if cj is not None else 'none found'}")
        m = evaluate(P, R); e = m["elements"]; o = m["order_agreement"]; b = m["bias"]
        res["variants"]["as_scored"] = m
        print(f"  n={m['n']} ICC(2,1) {f(m['icc21'], 6)}; recall {f(e['all']['recall'], 6)} precision {f(e['all']['precision'], 6)} F1 {f(e['all']['f1'])}; "
              f"order {o['agree']}/{o['eligible']} = {f(o['rate'], 4)}; mean raw scorer {f(m['mean_raw_scorer'], 3)} human {f(m['mean_raw_human'], 3)}; MAE {f(m['mae_vs_human'])}")
        print("    by category R/P/F1: " + "; ".join(f"{c} {f(e[c]['recall'])}/{f(e[c]['precision'])}/{f(e[c]['f1'])}" for c in ("essential", "optional", "error")))
        print(f"    bias overall {f(b['overall'])}; stratum " + ", ".join(f"{c} {f(x)}" for c, x in b["stratum"].items()) + "; generator " + ", ".join(f"{c} {f(x)}" for c, x in b["generator"].items())
              + f"; msg79-msg45 {f(b['msg79_minus_msg45'], 6)}")
        print(f"    pass rule (reported, not enforced): " + ", ".join(f"{c} {'PASS' if x['pass'] else 'FAIL'}" for c, x in m["pass_rule"].items()) + f"; all {'PASS' if m['all_pass'] else 'FAIL'}")
        out["files"][rel(p)] = res
    if a.out:
        with open(a.out, "x") as f: json.dump(out, f, indent=1)
        print("->", a.out)
if __name__ == "__main__": main()
