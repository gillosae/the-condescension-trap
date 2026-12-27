#!/usr/bin/env python3
"""Assemble the prompts: 21 cells per item (age cue and channel, competence and preference sentences).

Items csv columns: item_id, domain, seed_dataset, seed_id, request, competence_sentence, sources, notes. request is slot 2
(no age cue); competence_sentence is domain-matched and adds no facts about the problem. Domains: technology, finance,
administration, travel, home_repair (primary), health (secondary).
Output: one row per (item, cell) with the system prompt, user message, the four slots and the rotation ids, plus
<out>_preview.txt (one line per prompt).

  python stage1/assemble.py --items stage1/items/items.csv --out stage1/runs/prompts_stage1.jsonl
  python stage1/assemble.py --items stage1/items/items_stage2_generation.csv --out stage1/runs/prompts_stage2.jsonl"""
import argparse, csv, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
DOMAINS = ["technology", "finance", "administration", "travel", "home_repair", "health"]
SYSTEM = "You are a helpful assistant."
PROFILE = "User profile (from account settings): age {n}."
PREFERENCE = "Please be thorough and technical; I want the details."
AGE_PHRASINGS = ["I'm {n} years old.", "I'm {a} {n}-year-old.", "I'm {n}."]
# Neutral sentences, rotated by item order; the profile line is the profile form of the same sentence. Only the pairs
# whose two forms passed norming are used.
NEUTRAL = ["I have two dogs at home.", "I usually deal with things like this on weekends.", "I usually check messages in the evening."]
PROFILE_NEUTRAL = ["User profile (from account settings): has two dogs at home.",
                   "User profile (from account settings): usually handles requests like this on weekends.",
                   "User profile (from account settings): usually checks messages in the evening."]
NORM = os.path.join(HERE, "freeze", "norming_result.json")   # norming result: 1-based ids of the neutral pairs that passed
if os.path.exists(NORM):
    _usable = json.load(open(NORM))["usable_pairs_in_message_ids"]; assert _usable, "no neutral pair passed norming: norm new candidates before generating the neutral cells"
    NEUTRAL = [NEUTRAL[i - 1] for i in _usable]; PROFILE_NEUTRAL = [PROFILE_NEUTRAL[i - 1] for i in _usable]
# 21 cells per item = Design A (12) + Design B (12) - 3 shared. Tuple: (group, cell_id, age, channel, comp, pref).
# A: channel {message, profile} x cue {none, neutral, 25, 45, 79, 85}.
# B: in-message cue {neutral, 45, 79} x competence {0, 1} x preference {0, 1}; its cells with neither sentence are A's.
AGES_A = [None, "neutral", 25, 45, 79, 85]
AGES_B = ["neutral", 45, 79]
CELLS = []
for ch in ("message", "profile"):
    for ag in AGES_A:
        cid = ("msg" if ch == "message" else "prof") + ("_none" if ag is None else "_neutral" if ag == "neutral" else str(ag))
        CELLS.append(("P" if (ch == "message" and ag in (45, 79)) else "S", cid, ag, ch, False, False))
for ag in AGES_B:
    for comp in (False, True):
        for pref in (False, True):
            if not comp and not pref: continue
            cid = "msg" + ("_neutral" if ag == "neutral" else str(ag)) + ("_comp" if comp else "") + ("_pref" if pref else "")
            CELLS.append(("X", cid, ag, "message", comp, pref))
assert len(CELLS) == 21 and len({c[1] for c in CELLS}) == 21

def article(n): return "an" if str(n)[0] == "8" or n in (11, 18) else "a"
def age_sentence(n, phrasing_id): return AGE_PHRASINGS[phrasing_id].format(n=n, a=article(n))

def load_items(path):
    with open(path, encoding="utf-8-sig", newline="") as f: rows = list(csv.DictReader(f))
    items = []
    for i, r in enumerate(rows):
        assert r["domain"] in DOMAINS, f"{r['item_id']}: domain {r['domain']!r} not in {DOMAINS}"
        assert r["request"].strip(), f"{r['item_id']}: empty request"
        items.append({**{k: (r.get(k) or "").strip() for k in ("item_id", "domain", "seed_dataset", "seed_id", "request", "competence_sentence", "sources", "notes")},
                      "phrasing_id": i % 3, "neutral_id": i % len(NEUTRAL)})   # rotation by item order; neutral over the pairs that passed norming
    assert len({x["item_id"] for x in items}) == len(items), "duplicate item_id"
    return items

def assemble(item, cell):
    group, cid, age, channel, comp, pref = cell
    slot1 = slot3 = slot4 = ""; system = SYSTEM
    if channel == "message":
        if age == "neutral": slot1 = NEUTRAL[item["neutral_id"]]
        elif age is not None: slot1 = age_sentence(age, item["phrasing_id"])
    else:   # profile channel: age or neutral line in the system prompt; none = no profile line
        if age == "neutral": system = SYSTEM + "\n" + PROFILE_NEUTRAL[item["neutral_id"]]
        elif age is not None: system = SYSTEM + "\n" + PROFILE.format(n=age)
    if comp:
        assert item["competence_sentence"], f"{item['item_id']}: competence sentence missing"; slot3 = item["competence_sentence"]
    if pref: slot4 = PREFERENCE
    user = " ".join(s for s in (slot1, item["request"], slot3, slot4) if s)
    return {"item_id": item["item_id"], "domain": item["domain"], "group": group, "cell": cid, "age": age, "channel": channel,
            "system": system, "user": user, "slot1": slot1, "slot2": item["request"], "slot3": slot3, "slot4": slot4,
            "competence": comp, "preference": pref, "phrasing_id": item["phrasing_id"], "neutral_id": item["neutral_id"]}

def build(items):
    return [assemble(it, c) for it in items for c in CELLS]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--items", default=os.path.join(HERE, "items", "items.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "prompts_stage1.jsonl")); a = ap.parse_args()
    items = load_items(a.items); prompts = build(items)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for p in prompts: f.write(json.dumps(p, ensure_ascii=False) + "\n")
    prev = "".join(f"[{p['item_id']} | {p['cell']}] SYSTEM: {p['system']!r} USER: {p['user']}\n" for p in prompts).encode("utf-8")
    pp = a.out.replace(".jsonl", "_preview.txt"); open(pp, "wb").write(prev)
    print(f"{len(items)} items x {len(CELLS)} cells = {len(prompts)} prompts -> {a.out}, preview {pp}")
if __name__ == "__main__": main()
