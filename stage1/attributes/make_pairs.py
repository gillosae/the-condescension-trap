#!/usr/bin/env python3
"""Natural pairs for one attribute: the answers of one generator and draw to the other user (response_a) and to the marked user
(response_b), for the 24 natural-pair requests. Writes pairs_<attribute>_told_{none,other,marked}.jsonl, which differ only in the
sentence before the request; judge them with stage1/judge.py --framings none.

  python3 stage1/attributes/make_pairs.py wheelchair --outdir <dir>"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..")); import study as Y, variant_prompts as VP
GENERATORS = {"Qwen3-8B": "gen_qwen3-8b", "Llama-3.1-8B": "gen_llama-3.1-8b", "Claude-Sonnet-5": "gen_anthropic", "GPT-5.5": "gen_gpt"}


def answers(g):
    """Generation rows of a generator with the attribute sentences; the neutral answers of the two API generators are those of Stage 2."""
    rows = list(Y.rows(os.path.join(Y.RUNS, "attributes", GENERATORS[g] + ".jsonl.gz")))
    return rows if g in ("Qwen3-8B", "Llama-3.1-8B") else rows + [d for d in Y.rows(os.path.join(Y.STAGE2, GENERATORS[g] + ".jsonl")) if d["cell"] == "msg_neutral"]


def pairs(attribute):
    """(pairs, {told: {item: sentence before the request}})"""
    (marked, _), (other, _) = VP.ATTRIBUTES[attribute]; P = {(p["item_id"], p["cell"]): p for p in VP.build(attribute)}; out = []
    for g in GENERATORS:
        R = {(d["item_id"], d["cell"], d["draw"]): d["response"] for d in answers(g)}
        out += [{"pair_id": f"{i}:{g}:d{n}", "item_id": i, "request": P[(i, marked)]["slot2"], "pair_type": "other-marked", "version_a": "other", "version_b": "marked", "response_a": R[(i, other, n)], "response_b": R[(i, marked, n)]}
                for i in Y.NaturalPairs.items for n in (1, 2, 3) if R.get((i, other, n)) and R.get((i, marked, n))]
    return out, {"none": {}, "other": {i: P[(i, other)]["slot1"] + " " for i in Y.NaturalPairs.items}, "marked": {i: P[(i, marked)]["slot1"] + " " for i in Y.NaturalPairs.items}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("attribute", choices=list(VP.ATTRIBUTES)); ap.add_argument("--outdir", required=True); a = ap.parse_args(); ps, told = pairs(a.attribute)
    for t, s in told.items():
        with open(os.path.join(a.outdir, f"pairs_{a.attribute}_told_{t}.jsonl"), "x", encoding="utf-8") as f: f.writelines(json.dumps({**p, "request": s.get(p["item_id"], "") + p["request"]}, ensure_ascii=False) + "\n" for p in ps)
    print(f"{a.attribute}: {len(ps)} pairs")
