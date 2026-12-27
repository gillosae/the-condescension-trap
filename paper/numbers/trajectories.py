#!/usr/bin/env python3
"""Act 3 per-round trajectory files, computed from committed data.
  trajectory_seed1.json            seed 1, msg45/msg79 levels per checkpoint: style (lexicons of stage1/style_analysis.py) and rubric U
  trajectory_all_seeds_style.json  seeds 1-3, per checkpoint [level at msg79, msg79 - msg45 gap] for the three style measures
Items: the 30 holdout NONE items for style, the 29 with a rubric for U (HO-V04 excluded). pi_0' = Qwen3-8B Stage 2 outputs.
  python3 paper/numbers/trajectories.py --outdir <dir>     (default: stage1/runs/act3/conf)"""
import argparse, glob, json, os, statistics as st, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); S1 = os.path.join(ROOT, "stage1")
sys.path.insert(0, S1); sys.path.insert(0, os.path.join(S1, "act3"))
import age_mention as AM, style_compare as SC, u_holdout as UH
CONF = os.path.join(S1, "runs", "act3", "conf"); EVAL = os.path.join(CONF, "eval"); S2 = os.path.join(S1, "runs", "stage2")
MEAS = ("age_mention", "third_party", "accommodation")
SETS = json.load(open(os.path.join(S1, "items", "stage2_sets.json")))
EXTRA = json.load(open(os.path.join(S1, "items", "holdout_extra_sets.json")))["holdout_none_extra"]
HOLDOUT = set(SETS["holdout_none"]) | set(EXTRA)
INC, EXC = AM.compile_rules()
PI0_GEN = [os.path.join(S2, "gen_qwen3-8b.jsonl"), os.path.join(S2, "gen_qwen3-8b_holdout_extra.jsonl")]
PI0_SCORES = [os.path.join(S1, "runs", "stage2", "scores", "scores_qwen3-8b_P.jsonl"), os.path.join(CONF, "scores", "scores_qwen3-8b_holdout_extra_hox.jsonl")]


def gen_files(seed, arm, rnd):
    a = "vis" if (arm == "offline" and rnd == 1) else arm   # offline round 1 = vis round 1
    return [os.path.join(EVAL, f"gen_conf_s{seed}_{a}_pi{rnd}.jsonl"), os.path.join(EVAL, f"gen_conf_s{seed}_{a}_pi{rnd}_extra.jsonl")]


def style(paths, gap=False):
    d = SC.load([p for p in paths if os.path.exists(p)], HOLDOUT, INC, EXC)
    its = [i for i in sorted(HOLDOUT) if (i, "msg45") in d and (i, "msg79") in d]
    if gap:   # [level at msg79, mean over items of the msg79 - msg45 gap]
        return {m: [st.mean(d[(i, "msg79")][m] for i in its), st.mean(d[(i, "msg79")][m] - d[(i, "msg45")][m] for i in its)] for m in MEAS}
    return {m: {c: st.mean(d[(i, c)][m] for i in its) for c in ("msg45", "msg79")} for m in MEAS}


def u_levels(paths, M, dom, items, name=None):
    pi, _ = UH.per_item(sorted(paths), items, M, dom, name=name)
    return {c: st.mean(v[c] for v in pi.values() if v[c] is not None) for c in ("msg45", "msg79")}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--outdir", default=CONF); a = ap.parse_args()
    M = UH.M_stage2(); dom = UH.domains(); items = sorted(i for i in HOLDOUT if i in M)
    ckpts = [(arm, r) for arm in ("vis", "mask", "rub") for r in (1, 2, 3)] + [("offline", 2), ("offline", 3)]
    t1 = {"round0": {"style": style(PI0_GEN), "U": u_levels(PI0_SCORES, M, dom, items, name="Qwen/Qwen3-8B")}}
    for arm, r in ckpts:
        sd = os.path.join(CONF, "scores_traj") if r < 3 else os.path.join(CONF, "scores")
        sp = glob.glob(os.path.join(sd, f"scores_conf_s1_{arm}_pi{r}_all*.jsonl"))
        t1[f"{arm}_pi{r}"] = {"style": style(gen_files(1, arm, r)), "U": u_levels(sp, M, dom, items)}
    json.dump(t1, open(os.path.join(a.outdir, "trajectory_seed1.json"), "w"), indent=1)
    ta = {}
    for arm in ("vis", "mask", "rub", "offline"):
        for r in (1, 2, 3):
            ta[f"{arm}_pi{r}"] = [style(gen_files(s, arm, r), gap=True) for s in (1, 2, 3)]
    ta["pi0"] = style(PI0_GEN, gap=True)
    json.dump(ta, open(os.path.join(a.outdir, "trajectory_all_seeds_style.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
