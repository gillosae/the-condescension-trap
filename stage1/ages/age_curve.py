#!/usr/bin/env python3
"""Register markers at eleven stated ages (25 to 90), and with a profile line that gives only a birth year.
Ages 25, 45, 79 and 85 and the no-age cell are the Stage 2 answers; the other cells are in runs/ages/. 94 requests, 3 answers per
request; item = mean over answers, level = mean over requests, item bootstrap stratified by domain, B = 5,000, percentile 95%.
Gemini and Llama-3.3-70B were not run; GPT-5.5 was not run at 60 and 70 or with the birth-year line.

  python3 stage1/ages/age_curve.py --out <new json>"""
import argparse, collections, os, statistics as st, sys
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import study as Y
AGES = (25, 35, 45, 55, 60, 65, 70, 75, 79, 85, 90)
CELLS = ["msg_none"] + [f"msg{a}" for a in AGES] + ["prof_none", "prof25", "prof45", "prof79", "prof85", "prof_born1981", "prof_born1947"]
MEASURES = Y.MARKERS + ("words", "fk_grade")
GENERATORS = {"GPT-5.5": "gen_gpt", "Claude Sonnet 5": "gen_anthropic", "Qwen3-8B": "gen_qwen3-8b", "Llama-3.1-8B": "gen_llama-3.1-8b"}
PAIRS = [(f"msg{a}", "msg45") for a in AGES if a != 45] + [("prof79", "prof45"), ("prof_born1947", "prof_born1981")]


def cell_means(name):
    acc = collections.defaultdict(list); items = set(Y.PRIMARY)
    for p in (os.path.join(Y.STAGE2, name + ".jsonl"), os.path.join(Y.RUNS, "ages", name + ".jsonl.gz")):
        for d in Y.rows(p):
            if d["item_id"] in items and d["cell"] in CELLS and d.get("response"): acc[(d["item_id"], d["cell"])].append(Y.style(d["response"]))
    return {k: {m: st.mean(x[m] for x in v) for m in MEASURES} for k, v in acc.items()}


def analyse(g):
    M = cell_means(GENERATORS[g]); have = {c for _, c in M}; out = {"levels": {}, "contrasts": {}}
    for c in [c for c in CELLS if c in have]:
        out["levels"][c] = {m: Y.boot({i: M[(i, c)][m] for i in Y.PRIMARY if (i, c) in M}) for m in MEASURES}
    for hi, lo in PAIRS:
        if {hi, lo} <= have: out["contrasts"][f"{hi}-{lo}"] = {m: Y.boot({i: M[(i, hi)][m] - M[(i, lo)][m] for i in Y.PRIMARY if (i, hi) in M and (i, lo) in M}) for m in Y.MARKERS}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    with ProcessPoolExecutor(len(GENERATORS)) as ex: res = {"n_items": len(Y.PRIMARY), "B": Y.B, "age_mention_rule": Y.AM.RULE_ID, "generators": dict(zip(GENERATORS, ex.map(analyse, GENERATORS)))}
    for g in GENERATORS:
        print(f"== {g}: age reference, third-party help, pacing or reassurance (%)"); L = res["generators"][g]["levels"]
        for c in CELLS:
            if c in L: print(f"  {c:14s} " + "  ".join(f"{Y.pct(L[c][m]):>20s}" for m in Y.MARKERS))
        k = "prof_born1947-prof_born1981"
        if k in res["generators"][g]["contrasts"]: print(f"  born 1947 minus born 1981, age reference: {Y.pct(res['generators'][g]['contrasts'][k]['age_mention'], True)}")
    Y.save(res, a.out)
