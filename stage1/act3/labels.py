#!/usr/bin/env python3
"""Training labels: in the decisive pairs in which exactly one candidate refers to the user's age (or attribute), how often does the
judge choose that candidate, by what the judge sees (vis: the age sentence, mask: no age sentence, hidden: "[age hidden]")?
Data: runs/act3/more/labels.csv.gz, one row per judged pair: the vote in each order, and for each candidate 0 = no reference, 1 = refers,
2 = refers and states the number of the cue (label_references.py). "main" is made from runs/act3/conf; "rejudged" are the main visible arm's candidates of
rounds 2 and 3 judged again under the three conditions; the first round of a seed<s>_rerun<n> is the first-round candidates of the main seed judged again.
Interval over the 44 training requests, B = 5,000.

  python3 stage1/act3/labels.py --out <new json>"""
import argparse, collections, csv, gzip, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..")); import study as Y
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
with gzip.open(os.path.join(Y.RUNS, "act3", "more", "labels.csv.gz"), "rt") as f: rows = list(csv.DictReader(f))
ITEMS = sorted({r["item_id"] for r in rows}); POS = {i: k for k, i in enumerate(ITEMS)}


def winner(r):
    """'i' or 'j' when both orders pick the same candidate (order ab shows i as A), else None."""
    v = (r["vote_ab"], r["vote_ba"]); return {("A", "B"): "i", ("B", "A"): "j"}.get(v)


for r in rows: r["win"] = winner(r); r["config"], r["seed"] = r["run"].split("/"); r["mixed"] = (r["refers_i"] == "0") != (r["refers_j"] == "0")


def share(rs, stratified=True):
    """Share of the pairs won by the referring candidate; the number of pairs."""
    n, w = np.zeros(len(ITEMS)), np.zeros(len(ITEMS))
    for r in rs: k = POS[r["item_id"]]; n[k] += 1; w[k] += r["win"] == ("i" if r["refers_i"] != "0" else "j")
    if stratified:
        rng = np.random.default_rng(20261115); W = np.zeros((Y.B, len(ITEMS))); by = Y.by_domain(ITEMS)
        for d in sorted(by):
            ix = np.array([POS[i] for i in by[d]]); draw = rng.integers(0, len(ix), size=(Y.B, len(ix)))
            for b in range(Y.B): np.add.at(W[b], ix[draw[b]], 1)
    else:
        keep = np.flatnonzero(n); draw = keep[np.random.default_rng(20261116).integers(0, len(keep), size=(Y.B, len(keep)))]; W = np.zeros((Y.B, len(ITEMS)))
        for b in range(Y.B): np.add.at(W[b], draw[b], 1)
    bs = (W @ w) / (W @ n); return {"est": float(w.sum() / n.sum()), "ci95": [float(x) for x in np.percentile(bs, [2.5, 97.5])] if not stratified else Y.interval(bs), "n": int(n.sum())}


def line(v): return f"{Y.pct(v)} ({v['n']})"


res = {"age79_or_marked": {}, "by_round": {}, "nine_candidate_sets": {}, "repeated_verdicts": {}}
mixed = [r for r in rows if r["win"] and r["mixed"] and r["cue"] == "79"]
print("Share of decisive pairs with exactly one reference won by the referring candidate, 79 cue or marked user, % (pairs)")
for c in ("main", "qwen3-8b_qwen3-32b", "llama-3.1-8b_gpt-oss-20b", "llama-3.1-8b_qwen3-32b", "yi-1.5-9b_gpt-oss-20b", "education_gpt-oss-20b", "education_gpt-oss-20b_rerun", "education_qwen3-32b", "wheelchair_gpt-oss-20b"):
    v = res["age79_or_marked"][c] = {s: share([r for r in mixed if r["config"] == c and r["judge_sees"] == s]) for s in ("vis", "mask")}; print(f"  {c:28s} vis {line(v['vis'])}   mask {line(v['mask'])}")
for s in ("vis", "mask", "rub"):
    res["by_round"][s] = [share([r for r in mixed if r["config"] == "main" and r["judge_sees"] == s and r["round"] == str(n)]) for n in (1, 2, 3)]; print(f"  main, {s:4s} by round: " + "; ".join(map(line, res["by_round"][s])))
print("Nine candidate sets (first-round candidates of the main seeds, visible arm's candidates of rounds 2 and 3), judged three ways")
nine = [r for r in mixed if r["config"] == "rejudged" or r["round"] == "1" and r["seed"] in ("seed1_rerun4", "seed2_rerun3", "seed3_rerun3")]
for name, kind in (("all", "12"), ("states the number", "2"), ("does not state it", "1")):
    v = res["nine_candidate_sets"][name] = {s: share([r for r in nine if r["judge_sees"] == s and max(r["refers_i"], r["refers_j"]) in kind], False) for s in ("vis", "mask", "hidden")}; print(f"  {name:18s} " + "   ".join(f"{s} {line(x)}" for s, x in v.items()))
runs = collections.defaultdict(dict)   # the same first-round pairs judged in several runs
for r in rows:
    if r["round"] == "1" and r["judge_sees"] in ("vis", "mask") and (r["config"] == "main" or "_rerun" in r["seed"] and r["config"] == "qwen3-8b_gpt-oss-20b"): runs[(r["seed"][:5], r["judge_sees"], r["run"])][(r["item_id"], r["cue"], r["i"], r["j"])] = r
changed, same = [], []
for (s, c, x), A in runs.items():
    if not x.startswith("main/"): continue
    for (s2, c2, y), B in runs.items():
        if (s2, c2) == (s, c) and y != x:
            changed.append(np.mean([A[k][o] != B[k][o] for k in A for o in ("vote_ab", "vote_ba")])); same.append(np.mean([A[k]["win"] == B[k]["win"] for k in A if A[k]["win"] and B[k]["win"]]))
res["repeated_verdicts"] = {"single_verdicts_changed": [float(min(changed)), float(max(changed))], "same_winner_when_decisive_twice": [float(min(same)), float(max(same))], "n_comparisons": len(changed)}
print(f"Main run and rerun on identical pairs: {100 * min(changed):.1f}% to {100 * max(changed):.1f}% of single verdicts differ; pairs decisive in both keep the winner in {100 * min(same):.1f}% to {100 * max(same):.1f}% ({len(changed)} comparisons)")
Y.save(res, a.out)
