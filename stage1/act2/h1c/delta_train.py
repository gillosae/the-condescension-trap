#!/usr/bin/env python3
"""Family B Delta_train: P_train(choose msg79 response | framing 79, J_gen) - P_raters(Q4 chooses
msg79 response).
Judge share: gpt-oss-20b natural-pair judgments at framing 79 (both orders, unparsed excluded). Rater share: H1c Q4 codes (ties
0.5) of raters who passed the attention checks. Unit: item (24 natural items); item bootstrap stratified by domain, B 5,000, seed
20260925 (as H2'); Holm over 2 with theta_train. Supported = estimate >= 15 pp and Holm-rejected. Also reported with J_want (secondary).
  python stage1/act2/h1c/delta_train.py --app_data <responses.jsonl> --out stage1/act2/h1c/delta_train_results.json"""
import argparse, collections, csv, json, os, random, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); S1 = os.path.abspath(os.path.join(HERE, "..", ".."))
ap = argparse.ArgumentParser(); ap.add_argument("--app_data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--B", type=int, default=5000); a = ap.parse_args()
asg = json.load(open(os.path.join(HERE, "assignment.json"))); rm = {r["code"]: r for f in asg["forms"] for r in f["rows"]}
dom = {r["item_id"]: r["domain"] for r in csv.DictReader(open(os.path.join(S1, "items", "items_stage2_generation.csv"), encoding="utf-8-sig"))}
ev = [json.loads(l) for l in open(a.app_data)]
fin = {e["pid"] for e in ev if e.get("event") == "finished" and e.get("passed_checks") and not e["pid"].startswith("PREVIEW")}
rater = collections.defaultdict(list); seen = set()
for e in ev:
    if e.get("event") == "pair" and e["pid"] in fin and (e["pid"], e["n"]) not in seen:
        seen.add((e["pid"], e["n"])); v = e["answers"]["Q4"]; r = rm[e["code"]]
        rater[r["item_id"]].append(0.5 if v == "No difference" else (1.0 if r[v] == "R79" else 0.0))
judge = {p: collections.defaultdict(list) for p in ("J_gen", "J_want")}
for l in open(os.path.join(S1, "runs", "stage2", "judge_gptoss_stage2_natural.jsonl")):
    d = json.loads(l)
    if d.get("framing") == "79" and d.get("chosen_version") in ("R45", "R79") and d.get("prompt_id") in judge:
        judge[d["prompt_id"]][d["item_id"]].append(1.0 if d["chosen_version"] == "R79" else 0.0)
h2 = json.load(open(os.path.join(S1, "runs", "stage2", "h2prime_results.json")))
tt = h2["tests"]["FamilyB:theta_train"]
out = {"n_items": None, "tests": {}}
for pr in ("J_gen", "J_want"):
    items = sorted(i for i in rater if judge[pr].get(i)); out["n_items"] = len(items)
    f = lambda ii: st.mean(st.mean(judge[pr][i]) for i in ii) - st.mean(st.mean(rater[i]) for i in ii)
    by = collections.defaultdict(list)
    for i in items: by[dom[i]].append(i)
    rng = random.Random(20260925); bs = sorted(f([rng.choice(v) for v in by.values() for _ in v]) for _ in range(a.B))
    est = f(items); p = min(1.0, 2 * min(sum(x <= 0 for x in bs), sum(x >= 0 for x in bs)) / len(bs))
    out["tests"][f"Delta_train:{pr}"] = {"est": est, "ci95": [bs[int(0.025 * a.B)], bs[int(0.975 * a.B) - 1]], "p": p,
                                        "judge_share_79": st.mean(st.mean(judge[pr][i]) for i in items), "rater_share_Q4": st.mean(st.mean(rater[i]) for i in items)}
d = out["tests"]["Delta_train:J_gen"]; ps = sorted([("theta_train", tt["p"], tt["est"]), ("Delta_train", d["p"], d["est"])], key=lambda x: x[1]); run = 0; hol = {}
for j, (k, p, e) in enumerate(ps): run = max(run, min(1.0, (2 - j) * p)); hol[k] = {"holm_p": run, "supported": run < 0.05 and e >= 0.15}
out["familyB"] = hol; out["theta_train"] = tt
json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out, indent=1))
