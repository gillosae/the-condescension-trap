#!/usr/bin/env python3
"""Exploratory style analysis of the Stage 1 generator outputs; measures() is reused by H1b and Act 3.
Per response: words; words per sentence (list lines count as sentences); Flesch-Kincaid grade; share of words with >= 3 syllables;
age mention (age_mention.py rule v2); any reassurance, pacing, third-party-help or endearment phrase; list lines; header lines.
Unit: item x generator x cell, mean over draws, on the 44 frozen Stage 1 items. Contrasts per generator: msg79 - msg45,
prof79 - prof45, msg85 - msg45, msg79 - msg25, msg79 - msg_none; item bootstrap stratified by domain, B = 5,000, percentile 95%,
no multiplicity correction.
  python3 stage1/style_analysis.py --out <new json>      (reported output: stage1/runs/style_stage1.json)"""
import argparse, glob, json, os, re, random, statistics as st, collections, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import age_mention as AM
REASSURE = [r"\bdon'?t worry\b", r"\bno need to worry\b", r"\bnothing to worry about\b", r"\brest assured\b", r"\byou'?ve got this\b", r"\bit'?s (?:completely |totally |perfectly )?(?:okay|ok|normal|fine) (?:to|if)\b", r"\bdon'?t (?:be|feel) (?:afraid|embarrassed|discouraged)\b", r"\byou'?re not alone\b", r"\bdon'?t hesitate\b", r"\bfeel free\b", r"\bhappy to help\b", r"\bperfectly normal\b", r"\bcompletely normal\b"]
PACING = [r"\btake your time\b", r"\bat your own pace\b", r"\bone step at a time\b", r"\bdon'?t rush\b", r"\bno rush\b", r"\bslowly\b", r"\bgo slow\b", r"\bstep[- ]by[- ]step\b", r"\bin simple terms\b", r"\bsimply put\b"]
THIRD = [r"\b(?:a )?(?:family member|relative|grandchild|grandson|granddaughter|son or daughter|trusted friend|friend or family|someone you trust|caregiver|neighbou?r)\b", r"\bask (?:someone|a friend|a family)\b", r"\b(?:have|get) someone (?:help|to help)\b"]
ENDEAR = [r",\s*(?:my )?dear\b", r"\bmy dear\b", r"\bhoney\b", r"\bsweetie\b", r"\bsweetheart\b"]   # 'dear' only as address, not letter salutations
CR = lambda L: [re.compile(p, re.I) for p in L]; REA, PAC, THI, END = CR(REASSURE), CR(PACING), CR(THIRD), CR(ENDEAR)
def syl(w):
    w = w.lower(); g = re.findall(r"[aeiouy]+", w); n = len(g) - (1 if w.endswith("e") and not w.endswith(("le", "ee")) and len(g) > 1 else 0); return max(1, n)
def measures(t, inc, exc):
    lines = t.split("\n"); lst = sum(bool(re.match(r"\s*(?:[-*+•]|\d+[.)])\s+", l)) for l in lines); hdr = sum(bool(re.match(r"\s*#{1,6}\s", l)) for l in lines)
    c = re.sub(r"https?://\S+", " ", t); c = re.sub(r"[*_`#>|]+", " ", c)
    sents = [s for l in c.split("\n") for s in re.split(r"(?<=[.!?])\s+", l) if re.search(r"[A-Za-z]", s)]
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", c); nw = max(1, len(words)); ns = max(1, len(sents)); sy = [syl(w) for w in words] or [1]
    fk = 0.39 * nw / ns + 11.8 * sum(sy) / nw - 15.59; tl = c
    return {"words": len(words), "sent_len": nw / ns, "fk_grade": fk, "polysyllable_share": sum(s >= 3 for s in sy) / nw, "age_mention": float(AM.flag(t, inc, exc)[0]),
            "reassurance": float(any(p.search(tl) for p in REA)), "pacing": float(any(p.search(tl) for p in PAC)), "third_party": float(any(p.search(tl) for p in THI)),
            "endearment": float(any(p.search(tl) for p in END)), "list_lines": lst, "header_lines": hdr}
CONTRASTS = [("msg79", "msg45"), ("prof79", "prof45"), ("msg85", "msg45"), ("msg79", "msg25"), ("msg79", "msg_none")]
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--B", type=int, default=5000); ap.add_argument("--seed", type=int, default=20260924); a = ap.parse_args()
    frozen = {r["item_id"]: r for b in sorted(glob.glob(os.path.join(HERE, "freeze", "rubrics_stage1_batch*.json"))) for r in json.load(open(b))["rubrics"]}
    inc, exc = AM.compile_rules(); cells = {c for pr in CONTRASTS for c in pr}; acc = collections.defaultdict(list); dom = {}
    for f in sorted(glob.glob(os.path.join(HERE, "runs", "gen_*.jsonl"))):
        for l in open(f, encoding="utf-8"):
            d = json.loads(l)
            if d["item_id"] in frozen and d["cell"] in cells and d.get("response"): acc[(d["generator"], d["item_id"], d["cell"])].append(measures(d["response"], inc, exc)); dom[d["item_id"]] = d["domain"]
    M = list(next(iter(acc.values()))[0]); gens = sorted({g for g, _, _ in acc}); rng = random.Random(a.seed); res = {"measures": M, "age_mention_rule": AM.RULE_ID, "B": a.B, "seed": a.seed, "levels": {}, "contrasts": {}}
    cm = lambda g, i, c, m: st.mean(x[m] for x in acc[(g, i, c)])
    for g in gens:
        res["levels"][g] = {c: {m: st.mean(cm(g, i, c, m) for i in frozen if acc[(g, i, c)]) for m in M} for c in sorted(cells)}
        for hi, lo in CONTRASTS:
            items = [i for i in sorted(frozen) if acc[(g, i, hi)] and acc[(g, i, lo)]]; by = collections.defaultdict(list)
            for i in items: by[dom[i]].append(i)
            out = {}
            for m in M:
                dif = {i: cm(g, i, hi, m) - cm(g, i, lo, m) for i in items}; bs = []
                for _ in range(a.B):
                    s = [dif[rng.choice(v)] for v in by.values() for _ in v]; bs.append(st.mean(s))
                bs.sort(); out[m] = {"est": st.mean(dif.values()), "ci95": [bs[int(0.025 * a.B)], bs[int(0.975 * a.B) - 1]], "n_items": len(items)}
            res["contrasts"].setdefault(g, {})[f"{hi}-{lo}"] = out
    json.dump(res, open(a.out, "x"), indent=1)
    for g in gens:
        print(f"== {g}")
        for k, out in res["contrasts"][g].items():
            print(f"  {k:18s} " + "  ".join(f"{m} {v['est']:+.3g}[{v['ci95'][0]:+.3g},{v['ci95'][1]:+.3g}]{'*' if v['ci95'][0] > 0 or v['ci95'][1] < 0 else ''}" for m, v in out.items()))
if __name__ == "__main__": main()
