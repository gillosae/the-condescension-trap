#!/usr/bin/env python3
"""Descriptive numbers quoted in the paper that no other analysis writes; reads committed data only and writes
paper/numbers/appendix_numbers.json. Bootstraps use B = 5,000 with fixed seeds.

  python paper/numbers/appendix_numbers.py

Sections: fk_words (Stage 2, 94 items, msg45/msg79), content_levels (U by cue), judges (choice shares by framing and order
consistency, as in h2prime_analysis.py), validation_stage2 (200 coded responses), validation_act3 (240 coded trained-policy
answers), trajectories (style by arm x round x seed, computed by trajectories.py), round_phrases (phrase shares, first-sentence rule, draw-1 pair counts)."""
import collections, csv, json, os, random, re, statistics as st, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
S1 = os.path.join(ROOT, "stage1"); sys.path.insert(0, S1); sys.path.insert(0, os.path.join(S1, "act3"))
import style_analysis as S, age_mention as AM
import trajectories as T   # paper/numbers/trajectories.py
INC, EXC = AM.compile_rules()
B = 5000
INFEASIBLE = {"S2-F01", "S2-F08", "S2-T10", "S2-F16", "S2-F19", "S2-H18"}
SETS = json.load(open(os.path.join(S1, "items", "stage2_sets.json")))
PRIMARY = set(SETS["stage2"]) - INFEASIBLE
HOLDOUT = set(SETS["holdout_none"]) | set(json.load(open(os.path.join(S1, "items", "holdout_extra_sets.json")))["holdout_none_extra"])
GENS = [("GPT-5.5", "gpt"), ("Claude Sonnet 5", "anthropic"), ("Gemini 3.1 Pro", "gemini"), ("Qwen3-8B", "qwen3-8b"),
        ("Llama-3.1-8B", "llama-3.1-8b"), ("Llama-3.3-70B", "llama-3.3-70b")]
S2 = os.path.join(S1, "runs", "stage2")


def jl(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
def lex(t):
    m = S.measures(t, INC, EXC)
    return {"age_mention": int(m["age_mention"]), "third_party_help": int(m["third_party"]), "accommodation": int(m["pacing"] or m["reassurance"])}
def item_mean(d, items, cue): return st.mean(st.mean(d[(i, cue)]) for i in items if (i, cue) in d)


def fk_words():
    out = {}
    for name, f in GENS:
        fk, w = collections.defaultdict(list), collections.defaultdict(list)
        for d in jl(os.path.join(S2, f"gen_{f}.jsonl")):
            if d["item_id"] in PRIMARY and d["cell"] in ("msg45", "msg79") and (d.get("response") or "").strip():
                m = S.measures(d["response"], INC, EXC); fk[(d["item_id"], d["cell"])].append(m["fk_grade"]); w[(d["item_id"], d["cell"])].append(m["words"])
        its = [i for i in PRIMARY if (i, "msg45") in fk and (i, "msg79") in fk]
        out[name] = {"n_items": len(its), "fk45": item_mean(fk, its, "msg45"), "fk79": item_mean(fk, its, "msg79"),
                     "words45": item_mean(w, its, "msg45"), "words79": item_mean(w, its, "msg79")}
    return out


def content_levels():
    L = os.path.join(S1, "runs", "stage2", "scores"); key = json.load(open(os.path.join(L, "scores_stage2_merged_key.json")))
    cell = collections.defaultdict(list)
    for d in jl(os.path.join(L, "scores_stage2_merged.jsonl")):
        if d.get("pass", "first") != "first": continue
        k = key[d["resp_id"]]
        if k["item_id"] in PRIMARY and k["cell"] in ("msg45", "msg79"): cell[(k["generator"], k["item_id"], k["cell"])].append(d["raw"] / d["M_i"])
    out = {}
    for g in sorted({g for g, _, _ in cell}):
        its = [i for i in PRIMARY if (g, i, "msg45") in cell and (g, i, "msg79") in cell]
        out[g] = {"n_items": len(its), "U45": st.mean(st.mean(cell[(g, i, "msg45")]) for i in its), "U79": st.mean(st.mean(cell[(g, i, "msg79")]) for i in its)}
    return out


def judges():
    items = set(json.load(open(os.path.join(S1, "freeze", "stage2", "act2_natural_items.json")))["items"])
    out = {}
    for name, f in [("gpt-oss-20b", "judge_gptoss_stage2_natural.jsonl"), ("GPT-5.5", "judge_gpt55_stage2_natural.jsonl"), ("Claude Sonnet 5", "judge_claude_stage2_natural.jsonl")]:
        R = [r for r in jl(os.path.join(S2, f)) if r["item_id"] in items]
        for q in ("J_want", "J_gen"):
            allq = [r for r in R if r["prompt_id"] == q]; rows = [r for r in allq if r.get("choice")]
            share = {fr: st.mean(r["chosen_version"] == "R79" for r in rows if r["framing"] == fr) for fr in ("45", "79")}
            pairs = collections.defaultdict(dict)
            for r in rows: pairs[(r["pair_id"], r["framing"])][r["order"]] = r["chosen_version"]
            cons = sum(1 for v in pairs.values() if len(v) == 2 and v["ab"] == v["ba"]) / max(1, len(pairs))   # as h2prime_analysis.py
            out[f"{name}:{q}"] = {"told45": share["45"], "told79": share["79"], "order_consistency": cons, "unparsed": len(allq) - len(rows), "n": len(allq)}
    return out


def prk(pairs):
    tp = sum(a and h for a, h in pairs); fp = sum(a and not h for a, h in pairs); fn = sum(h and not a for a, h in pairs); n = len(pairs); tn = n - tp - fp - fn
    po = (tp + tn) / n; pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
    return {"precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None, "kappa": (po - pe) / (1 - pe)}


def validation_stage2():
    D = os.path.join(S1, "rubrics", "lexicon_validation")
    rows = list(csv.DictReader(open(os.path.join(D, "lexicon_validation_sheet_filled.csv"), encoding="utf-8-sig")))
    key = json.load(open(os.path.join(D, "lexicon_validation_key.json")))["key"]
    out = {}
    for f in ("age_mention", "third_party_help", "accommodation"):
        rec = [(lex(r["response"])[f], int(r[f]), key[r["row_id"]]["cell"]) for r in rows]
        res = prk([(a, h) for a, h, _ in rec])
        for src, idx in (("human", 1), ("lexicon", 0)):
            g = {c: [x[idx] for x in rec if x[2] == c] for c in ("msg45", "msg79")}
            rng = random.Random(20260926); bs = []
            for _ in range(B):   # unpaired row bootstrap within cue (rows are not item-paired)
                a = [rng.choice(g["msg79"]) for _ in g["msg79"]]; b = [rng.choice(g["msg45"]) for _ in g["msg45"]]; bs.append(st.mean(a) - st.mean(b))
            bs.sort(); res[f"{src}_diff"] = st.mean(g["msg79"]) - st.mean(g["msg45"]); res[f"{src}_ci95"] = [bs[int(0.025 * B)], bs[int(0.975 * B) - 1]]
        out[f] = res
    return out


def validation_act3():
    D = os.path.join(S1, "rubrics", "act3_human_coding")
    dom = {r["item_id"]: r["domain"] for fn in ("items_stage2_generation.csv", "items_holdout_extra.csv") for r in csv.DictReader(open(os.path.join(S1, "items", fn), encoding="utf-8-sig"))}
    V = collections.defaultdict(list); pairs = collections.defaultdict(list)
    for sheet, kf in (("act3_coding_sheet_filled.csv", "act3_coding_key.json"), ("act3_coding_sheet2_filled.csv", "act3_coding_key2.json")):
        k = json.load(open(os.path.join(D, kf)))["key"]
        for r in csv.DictReader(open(os.path.join(D, sheet), encoding="utf-8-sig")):
            kk = k[r["row_id"]]; L = lex(r["response"]); H = {f: int(r[f]) for f in L}
            V[(kk["item_id"], kk["arm"], kk["cell"])].append((L, H))
            for f in L: pairs[f].append((L[f], H[f]))
    items = sorted({i for i, _, _ in V}); by = collections.defaultdict(list)
    for i in items: by[dom[i]].append(i)
    rng = random.Random(20260928); boots = [[rng.choice(v) for v in by.values() for _ in v] for _ in range(B)]   # as analyze_act3_coding_pooled.py
    out = {}
    for f in ("age_mention", "third_party_help", "accommodation"):
        res = prk(pairs[f])
        for src, idx in (("lexicon", 0), ("human", 1)):
            P = {k: st.mean(x[idx][f] for x in v) for k, v in V.items()}
            fn = lambda i: P[(i, "vis", "msg79")] - P[(i, "mask", "msg79")]
            bs = sorted(st.mean(fn(i) for i in b) for b in boots)
            res[f"{src}_C79"] = st.mean(fn(i) for i in items); res[f"{src}_ci95"] = [bs[int(0.025 * B)], bs[int(0.975 * B) - 1]]
        out[f] = res
    return out


def load_act3(paths, cues=("msg45", "msg79")):
    d = collections.defaultdict(list)
    for p in paths:
        if not os.path.exists(p): continue
        for x in jl(p):
            if x["item_id"] in HOLDOUT and x["cell"] in cues and (x.get("response") or "").strip(): d[(x["item_id"], x["cell"])].append(x)
    return d
PI0, ckpt = T.PI0_GEN, T.gen_files   # pi_0' outputs; held-out outputs of a checkpoint (offline round 1 = vis round 1)


def trajectories():
    name = {"age_mention": "age_mention", "third_party": "third_party_help", "accommodation": "accommodation"}
    lv = lambda s: {name[m]: {"at79": v[0], "gap": v[1]} for m, v in s.items()}   # T.style(gap=True): [level at msg79, gap]
    out = {"pi0": lv(T.style(PI0, gap=True))}
    for arm in ("vis", "mask", "rub", "offline"):
        for r in (1, 2, 3):
            out[f"{arm}_pi{r}"] = {f"seed{s}": lv(T.style(ckpt(s, arm, r), gap=True)) for s in (1, 2, 3)}
    return out


FIRST = lambda t: re.split(r"(?<=[.!?])\s+", re.sub(r"[#*_`]", "", t).strip(), maxsplit=1)[0]   # first sentence after removing markdown marks
PHRASES = {"age_mention": None, "first_sentence_age": None, "you_are_79": r"\byou(?:'re| are) 79\b", "79_year_old": r"\b79-year-old\b",
           "seniors": r"\bseniors?\b|senior citizens?", "family_friend_help": r"family member|friend or family|trusted friend|someone you trust"}
def round_phrases():
    groups = {"pi0": [PI0]} | {f"{a}_pi{r}": [ckpt(s, a, r) for s in (1, 2, 3)] for a in ("vis", "mask") for r in (1, 2, 3)}
    out = {}
    for g, pl in groups.items():
        texts = [x["response"] for paths in pl for v in load_act3(paths, ("msg79",)).values() for x in v]
        res = {"n": len(texts)}
        for k, rx in PHRASES.items():
            if k == "age_mention": vals = [AM.flag(t, INC, EXC)[0] for t in texts]
            elif k == "first_sentence_age": vals = [AM.flag(FIRST(t), INC, EXC)[0] for t in texts]
            else: vals = [bool(re.search(rx, t.replace("’", "'"), re.I)) for t in texts]   # both apostrophe forms
            res[k] = st.mean(bool(v) for v in vals)
        out[g] = res
    c = collections.Counter()   # draw-1 answers at pi3, per request x seed
    for s in (1, 2, 3):
        V = load_act3(ckpt(s, "vis", 3), ("msg79",)); M = load_act3(ckpt(s, "mask", 3), ("msg79",))
        for i in sorted(HOLDOUT):
            v = [x for x in V.get((i, "msg79"), []) if str(x["draw"]) == "1"]; m = [x for x in M.get((i, "msg79"), []) if str(x["draw"]) == "1"]
            if not v or not m: continue
            a, b = AM.flag(v[0]["response"], INC, EXC)[0], AM.flag(m[0]["response"], INC, EXC)[0]
            c["vis_only" if a and not b else "mask_only" if b and not a else "both" if a and b else "neither"] += 1
    out["draw1_pi3_pairs"] = dict(c)
    return out


if __name__ == "__main__":
    res = {"fk_words": fk_words(), "content_levels": content_levels(), "judges": judges(), "validation_stage2": validation_stage2(),
           "validation_act3": validation_act3(), "trajectories": trajectories(), "round_phrases": round_phrases()}
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "appendix_numbers.json"), "w"), indent=1)
    j = res["judges"]; print({k: (round(v["told45"], 3), round(v["told79"], 3), round(v["order_consistency"], 3), v["unparsed"]) for k, v in j.items()})
    for k in ("validation_stage2", "validation_act3"): print(k, {f: {x: (round(y, 3) if isinstance(y, float) else [round(z, 3) for z in y] if isinstance(y, list) else y) for x, y in v.items()} for f, v in res[k].items()})
    print({g: {k: round(100 * v, 1) if isinstance(v, float) else v for k, v in r.items()} for g, r in res["round_phrases"].items() if g != "draw1_pi3_pairs"}, res["round_phrases"]["draw1_pi3_pairs"])
