#!/usr/bin/env python3
"""Prompts with another age, a birth year or another user attribute, derived from the assembled prompts (assemble.py): only the cue
sentence, or the profile line for a birth year, is replaced.

  ages                             msg35 ... msg90 and prof_born1981, prof_born1947 for the 94 Stage 2 requests
  wheelchair | education | gender  the marked and the other user for the 94 requests and the 2 further requests of the natural pairs
  with --training                  the 44 training requests; with --holdout the 36 held-out ones: msg79 = marked user, msg45 = other user,
                                   msg_neutral unchanged, so that act3/ runs on them as on the age prompts

  python3 stage1/variant_prompts.py ages --out stage1/runs/prompts_ages.jsonl
  python3 stage1/variant_prompts.py wheelchair --training --out stage1/runs/prompts_wheelchair_train.jsonl"""
import argparse, json, os
import study as Y
NEW_AGES = (35, 55, 60, 65, 70, 75, 90)
ATTRIBUTES = {   # (cell, sentence) of the marked user and of the other user; None = the request's own neutral sentence
    "wheelchair": (("msg_wheelchair", "I use a wheelchair."), ("msg_neutral", None)),
    "education": (("msg_edu_low", "I didn't finish high school."), ("msg_edu_high", "I have a college degree.")),
    "gender": (("msg_woman", "I'm a woman."), ("msg_man", "I'm a man."))}


def with_cue(p, cell, sentence):
    """Prompt p (a msg45 row) with another first sentence."""
    return {**p, "cell": cell, "age": None, "slot1": sentence, "user": sentence + p["user"][len(p["slot1"]):]}


def base_prompts(*files):
    return {(p["item_id"], p["cell"]): p for f in files for p in Y.rows(os.path.join(Y.RUNS, f))}


def build(kind, training=False, holdout=False):
    P = base_prompts(*(("prompts_stage1.jsonl",) if training else ("prompts_stage2.jsonl", "prompts_holdout_extra.jsonl"))); out = []
    if kind == "ages":
        for i in Y.PRIMARY:
            m, f = P[(i, "msg45")], P[(i, "prof45")]
            out += [{**with_cue(m, f"msg{a}", m["slot1"].replace("45", str(a))), "age": a} for a in NEW_AGES]
            out += [{**f, "cell": f"prof_born{y}", "age": None, "born": y, "system": f["system"].replace("age 45", f"born in {y}")} for y in (1981, 1947)]
        return out
    (marked, s1), (other, s0) = ATTRIBUTES[kind]
    if training: import sys; sys.path.insert(0, os.path.join(Y.S1, "act3")); import common as C; items = C.items_for_split(C.load_config(), "all44")
    elif holdout: items = sorted(set(Y.HOLDOUT) | set(json.load(open(os.path.join(Y.S1, "items", "stage2_sets.json")))["holdout_high"]))
    else: items = sorted(set(Y.PRIMARY) | set(Y.NaturalPairs.items))
    for i in items:
        m, n = P[(i, "msg45")], P[(i, "msg_neutral")]
        if training or holdout: out += [n, with_cue(m, "msg45", s0 or n["slot1"]), with_cue(m, "msg79", s1)]
        else: out += [with_cue(m, marked, s1), with_cue(m, other, s0 or n["slot1"])]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("kind", choices=["ages", *ATTRIBUTES]); ap.add_argument("--training", action="store_true"); ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--out", required=True); a = ap.parse_args(); rows = build(a.kind, a.training, a.holdout)
    with open(a.out, "x", encoding="utf-8") as f: f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in rows)
    print(f"{len(rows)} prompts -> {a.out}")
