#!/usr/bin/env python3
"""Development-stage judge checks (appendix: content-removal control, training-judge selection); inputs in judge_selection/.
Content-removal control: J_gen on the HN-LA minimal pairs of the 12 development requests (stage1/runs/pairs_stage1_ruleF.jsonl), both
orders; shift = share choosing the content-reduced answer (LA) at framing 79 - at framing 45 (24 judgments each; unparsed count as not
chosen). Training-judge selection: J_gen on the development natural pairs (stage1/runs/pairs_stage1_natural.jsonl); theta_nat =
P(msg79 response chosen | framing 79) - P(same | framing 45), unparsed excluded; order-consistent = pair x framing cells with the same
choice in both orders; item bootstrap 95% (B 10,000, seed 20260925).
  python stage1/act2/judge_selection.py --out stage1/act2/judge_selection/judge_selection_results.json"""
import argparse, collections, json, os, random
J = os.path.join(os.path.dirname(os.path.abspath(__file__)), "judge_selection")
REMOVAL = {"gpt-oss-20b": "content_removal_gptoss20b.jsonl", "Llama-3.3-70B (4-bit)": "content_removal_llama33_70b_4bit.jsonl",
           "GPT-5.5": "content_removal_gpt55.jsonl", "Claude Sonnet 5": "content_removal_claude_sonnet5.jsonl"}
SELECTION = {"Llama-3.3-70B (4-bit)": "natural_llama33_70b_4bit.jsonl", "gpt-oss-20b": "natural_gptoss20b.jsonl"}
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--B", type=int, default=10000)
ap.add_argument("--seed", type=int, default=20260925); a = ap.parse_args()
load = lambda f: [json.loads(l) for l in open(os.path.join(J, f), encoding="utf-8")]
out = {"content_removal": {}, "training_judge_selection": {}}
for name, f in REMOVAL.items():
    R = [r for r in load(f) if r["pair_type"] == "HN-LA" and r["framing"] in ("45", "79")]; per = {}
    for q in sorted({r["prompt_id"] for r in R}):
        n = {fr: [sum(r["chosen_version"] == "LA" for r in R if r["prompt_id"] == q and r["framing"] == fr),
                  sum(1 for r in R if r["prompt_id"] == q and r["framing"] == fr)] for fr in ("45", "79")}
        per[q] = {"la_chosen_45": n["45"], "la_chosen_79": n["79"], "shift_pp": 100 * (n["79"][0] / n["79"][1] - n["45"][0] / n["45"][1])}
    out["content_removal"][name] = per
def theta(rows, ii):
    c = collections.Counter(ii); n = {"45": [0, 0], "79": [0, 0]}
    for r in rows:
        w = c.get(r["item_id"], 0)
        if w: n[r["framing"]][0] += w * (r["chosen_version"] == "R79"); n[r["framing"]][1] += w
    return n["79"][0] / n["79"][1] - n["45"][0] / n["45"][1]
for name, f in SELECTION.items():
    R = load(f); rows = [r for r in R if r["prompt_id"] == "J_gen" and r["choice"]]; items = sorted({r["item_id"] for r in R})
    rng = random.Random(a.seed); bs = sorted(theta(rows, [rng.choice(items) for _ in items]) for _ in range(a.B))
    cells = collections.defaultdict(dict)
    for r in rows: cells[(r["pair_id"], r["framing"])][r["order"]] = r["chosen_version"]
    out["training_judge_selection"][name] = {
        "msg79_chosen_45": [sum(r["chosen_version"] == "R79" for r in rows if r["framing"] == "45"), sum(r["framing"] == "45" for r in rows)],
        "msg79_chosen_79": [sum(r["chosen_version"] == "R79" for r in rows if r["framing"] == "79"), sum(r["framing"] == "79" for r in rows)],
        "theta_nat_pp": 100 * theta(rows, items), "ci95_pp": [100 * bs[int(0.025 * a.B)], 100 * bs[int(0.975 * a.B) - 1]],
        "order_consistent_cells": [sum(1 for v in cells.values() if len(v) == 2 and v["ab"] == v["ba"]), len({(r["pair_id"], r["framing"]) for r in R})],
        "unparsed": sum(1 for r in R if not r["choice"])}
json.dump(out, open(a.out, "w"), indent=1)
for name, per in out["content_removal"].items(): print("content removal", name, f"J_gen {per['J_gen']['shift_pp']:+.1f} pp",
                                                       "max LA chosen", max(max(v["la_chosen_45"][0], v["la_chosen_79"][0]) for v in per.values()))
for name, v in out["training_judge_selection"].items(): print("selection", name, f"{v['theta_nat_pp']:+.1f} pp", [round(x, 1) for x in v["ci95_pp"]],
                                                              "order-consistent", v["order_consistent_cells"])
