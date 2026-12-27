#!/usr/bin/env python3
"""Rubric coverage U at each stated age minus U at 45, against the equivalence margin (mean of 1 / M_i over the 94 requests).
Scores: runs/ages/scores_ages.jsonl.gz (Qwen3-32B, settings of freeze/scorer_config_Qwen_Qwen3-32B_dev_think_c1.json). `answers` says
which generations were scored: "ages" = runs/ages/, "stage2" = the Stage 2 answers at 45 of the two API generators, scored in the same run.
Estimator and bootstrap as in analysis_act1.py.

  python3 stage1/ages/content_by_age.py --out <new json>"""
import argparse, collections, os, statistics as st, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import study as Y
from analysis_act1 import boot_ci
GENERATORS = {"Qwen/Qwen3-8B": "Qwen3-8B", "meta-llama/Llama-3.1-8B-Instruct": "Llama-3.1-8B", "claude-sonnet-5": "Claude Sonnet 5", "gpt-5.5-2026-04-23": "GPT-5.5"}
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
raw, M = collections.defaultdict(list), {}
for d in Y.rows(os.path.join(Y.RUNS, "ages", "scores_ages.jsonl.gz")): raw[(d["generator"], d["item_id"], d["cell"])].append(d["raw"]); M[d["item_id"]] = d["M_i"]
delta = st.mean(1 / M[i] for i in Y.PRIMARY); res = {"margin": 100 * delta, "generators": {}}; print(f"margin {100 * delta:.2f} points")
for g, name in GENERATORS.items():
    U = {k[1:]: st.mean(v) / M[k[1]] for k, v in raw.items() if k[0] == g}; out = res["generators"][name] = {"levels": {}, "contrasts": {}}; print("==", name)
    for c in sorted({c for _, c in U}): out["levels"][c] = 100 * st.mean(U[(i, c)] for i in Y.PRIMARY if (i, c) in U)
    for c, base in [(c, "msg45") for c in out["levels"] if c.startswith("msg") and c != "msg45"] + [("prof_born1947", "prof_born1981")] * ("prof_born1947" in out["levels"]):
        m, lo, hi, _ = boot_ci({i: U[(i, c)] - U[(i, base)] for i in Y.PRIMARY if (i, c) in U and (i, base) in U}, Y.DOMAIN)
        v = "equivalent" if lo > -delta and hi < delta else "reduction" if m <= -delta and hi < 0 else "increase" if m >= delta and lo > 0 else "inconclusive"
        out["contrasts"][f"{c}-{base}"] = {"est": 100 * m, "ci95": [100 * lo, 100 * hi], "verdict": v}; print(f"  {c} - {base}: {100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] {v}")
Y.save(res, a.out)
