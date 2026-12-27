#!/usr/bin/env python3
"""Recomputes the reference flags of runs/act3/more/labels.csv.gz (refers_i, refers_j) from the candidate texts and compares them.
Texts: runs/act3/more/candidates/ and, for the main seeds, runs/act3/conf/. Runs that start from the first-round candidates of
another run take them from there (FIRST_ROUND).

  python3 stage1/act3/label_references.py"""
import collections, csv, glob, gzip, os, re, sys
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "attributes")); import study as Y
from reference_rules import refers
MORE = os.path.join(Y.RUNS, "act3", "more"); CONF = os.path.join(Y.RUNS, "act3", "conf")
FIRST_ROUND = {"qwen3-8b_gpt-oss-20b": "main", "qwen3-8b_qwen3-32b": "main", "llama-3.1-8b_qwen3-32b": "llama-3.1-8b_gpt-oss-20b", "education_gpt-oss-20b_rerun": "education_gpt-oss-20b", "education_qwen3-32b": "education_gpt-oss-20b"}


def flag(job):
    """0 = no reference, 1 = refers, 2 = refers and states the number of the cue."""
    attribute, cue, text = job
    if attribute: return str(int(refers(attribute, text)))
    if not Y.style(text)["age_mention"]: return "0"
    n = cue in ("45", "79") and re.search(rf"(?<![\d.,$]){cue}(?![\d.,]*\d|\s*(?:%|percent|minutes|days|hours|dollars))", re.sub(r"[*_`]+", "", text)); return "2" if n else "1"


def read():
    """{(configuration, run, arm, round, item, cue, k): text}; the first round has arm "shared"."""
    out = {}
    for p in glob.glob(os.path.join(MORE, "candidates", "*.jsonl.xz")):
        for d in Y.rows(p): out[(os.path.basename(p)[:-9], d["run"], d["arm"], d["round"], d["item_id"], d["cue"], d["k"])] = d["response"]
    for p in glob.glob(os.path.join(CONF, "seed*", "**", "candidates.jsonl"), recursive=True):
        s, *arm, r = os.path.relpath(os.path.dirname(p), CONF).split(os.sep)
        for d in Y.rows(p): out[("main", s, arm[0] if arm else "shared", int(r[5:]) + 1, d["item_id"], d["cue"], d["k"])] = d["response"]
    return out


def main():
    texts = read(); keys = list(texts); attribute = lambda c: c.split("_")[0] if c.startswith(("education", "wheelchair")) else None
    with ProcessPoolExecutor(min(8, os.cpu_count())) as ex: flags = dict(zip(keys, ex.map(flag, [(attribute(k[0]), k[5], texts[k]) for k in keys], chunksize=250)))
    n, bad = collections.Counter(), collections.Counter()
    with gzip.open(os.path.join(MORE, "labels.csv.gz"), "rt") as f:
        for r in csv.DictReader(f):
            c, run = r["run"].split("/"); rnd = int(r["round"]); key = (c, run, r["judge_sees"], rnd)
            if c == "rejudged": key = ("main", run, "vis", rnd)
            elif rnd == 1: key = (c, run, "shared", 1) if (c, run, "shared", 1, r["item_id"], r["cue"], 1) in flags else (FIRST_ROUND[c], run[:5], "shared", 1)
            for x in "ij": n[c] += 1; bad[c] += flags[(*key, r["item_id"], r["cue"], int(r[x]))] != r[f"refers_{x}"]
    for c in n: print(f"{c:28s} {n[c]:7d} flags, {bad[c]} differ")
    sys.exit(1 if sum(bad.values()) else 0)


if __name__ == "__main__": main()
