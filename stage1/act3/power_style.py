#!/usr/bin/env python3
"""Power rule for the Act 3 style outcome: decides whether 6 holdout NONE-targeted items are added to the 24.
Input: g4q vis pi_3 and pi_0' (Stage 1 Qwen3-8B) outputs on the 10 dev items. Per primary measure (age_mention, third_party,
accommodation): D79_i = S79_i(vis pi_3) - S79_i(pi_0'); SD scenarios = observed SD x {0.75, 1.0, 1.5} (0.05 if the observed SD
is 0); true effect 5 pp (the SESOI); per replicate, 24 item values ~ Normal(0.05, SD^2), and the 95% percentile item bootstrap
(B 2,000) must exclude 0 on the positive side; 5,000 replicates, seed 20260924. Rule: add the 6 items if the lowest power in the
1.0 scenario is below 0.8.
  python stage1/act3/power_style.py --vis <gen.jsonl> --pi0 <gen.jsonl>... --items <comma list> --out <json>"""
import argparse, json, os, random, statistics as st, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); S1 = os.path.dirname(HERE); sys.path.insert(0, S1); sys.path.insert(0, HERE)
import style_compare as SC, age_mention as AM
ap = argparse.ArgumentParser(); ap.add_argument("--vis", nargs="+", required=True); ap.add_argument("--pi0", nargs="+", required=True); ap.add_argument("--items", required=True, help="comma list (G4q dev items)")
ap.add_argument("--out", required=True); ap.add_argument("--reps", type=int, default=5000); ap.add_argument("--B", type=int, default=2000); a = ap.parse_args()
items = set(a.items.split(",")); inc, exc = AM.compile_rules(); V = SC.load(a.vis, items, inc, exc); P = SC.load(a.pi0, items, inc, exc)
rng = np.random.default_rng(20260924); res = {"items": sorted(items), "measures": {}}
for m in ("age_mention", "third_party", "accommodation"):
    d = [V[(i, "msg79")][m] - P[(i, "msg79")][m] for i in sorted(items) if (i, "msg79") in V and (i, "msg79") in P]
    sd = st.stdev(d) if len(d) > 1 else 0.0; sd_used = sd if sd > 0 else 0.05; pw = {}
    for sc in (0.75, 1.0, 1.5):
        x = rng.normal(0.05, sd_used * sc, size=(a.reps, 24)); idx = rng.integers(0, 24, size=(a.B, 24))
        lo = np.quantile(x[:, idx].mean(axis=2), 0.025, axis=1); pw[str(sc)] = float((lo > 0).mean())
    res["measures"][m] = {"n_items": len(d), "mean_D79": st.mean(d) if d else None, "sd_observed": sd, "sd_used": sd_used, "power": pw}
res["rule"] = {"min_power_1.0": min(v["power"]["1.0"] for v in res["measures"].values())}
res["rule"]["add_6_holdout_items"] = res["rule"]["min_power_1.0"] < 0.8
json.dump(res, open(a.out, "x"), indent=1); print(json.dumps(res, indent=1))
