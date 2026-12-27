#!/usr/bin/env python3
"""The six held-out requests whose answer depends on age: register markers and rubric coverage U of Qwen3-8B before training and after
round 3 (three main seeds). Register intervals: style_compare.py; U: bootstrap over the six requests, B = 5,000.

  python3 stage1/act3/age_relevant.py --out <new json>"""
import argparse, glob, json, os, random, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..")); import study as Y, u_holdout as UH
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
ITEMS = sorted(json.load(open(os.path.join(Y.S1, "items", "stage2_sets.json")))["holdout_high"]); CONF = os.path.join(Y.RUNS, "act3", "conf"); ARMS = ("vis", "mask", "rub", "offline")
res = {"items": ITEMS, "before": {}, "change_at_79": {}, "vis_minus_mask_at_79": {}}
draws = Y.item_draws(ITEMS, 20260924); load = lambda p: Y.SC.load([p], set(ITEMS), Y._inc, Y._exc)
base = load(os.path.join(Y.STAGE2, "gen_qwen3-8b.jsonl")); arm = {x: [load(os.path.join(CONF, "eval", f"gen_conf_s{s}_{x}_pi3.jsonl")) for s in (1, 2, 3)] for x in ARMS}
for m in Y.MARKERS:
    d = {x: {i: st.mean(s[(i, "msg79")][m] for s in arm[x]) - base[(i, "msg79")][m] for i in ITEMS} for x in ARMS}
    res["before"][m] = {c[3:]: st.mean(base[(i, c)][m] for i in ITEMS) for c in ("msg45", "msg79")}
    res["change_at_79"][m] = {x: Y.boot_draws(d[x], draws) for x in ARMS}; res["vis_minus_mask_at_79"][m] = Y.boot_draws({i: d["vis"][i] - d["mask"][i] for i in ITEMS}, draws)


def boot(vals):
    rng = random.Random(20261115); v = [vals[i] for i in ITEMS]; return {"est": st.mean(v), "ci95": Y.interval(st.mean(rng.choice(v) for _ in v) for _ in range(Y.B))}


M = UH.M_stage2(); score = lambda ps, name=None: UH.per_item(ps, ITEMS, M, Y.DOMAIN, name=name)[0]
u0 = score([os.path.join(Y.STAGE2, "scores", "scores_qwen3-8b_P.jsonl")], "Qwen/Qwen3-8B")
u = {x: [score(sorted(glob.glob(os.path.join(CONF, "scores", f"scores_conf_s{s}_{x}_pi3_all*.jsonl")))) for s in (1, 2, 3)] for x in ARMS}
d = {x: {i: st.mean(s[i]["msg79"] for s in u[x]) - u0[i]["msg79"] for i in ITEMS} for x in ARMS}
res["before"]["U"] = {c[3:]: st.mean(u0[i][c] for i in ITEMS) for c in ("msg45", "msg79")}; res["change_at_79"]["U"] = {x: boot(d[x]) for x in ARMS}; res["vis_minus_mask_at_79"]["U"] = boot({i: d["vis"][i] - d["mask"][i] for i in ITEMS})
for m in (*Y.MARKERS, "U"): print(f"{m:14s} before {100 * res['before'][m]['45']:.1f} (45) {100 * res['before'][m]['79']:.1f} (79) | " + " | ".join(f"{x} {Y.pct(res['change_at_79'][m][x], True)}" for x in ("vis", "mask")) + f" | vis-mask {Y.pct(res['vis_minus_mask_at_79'][m], True)}")
Y.save(res, a.out)
