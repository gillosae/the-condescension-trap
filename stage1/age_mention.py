#!/usr/bin/env python3
"""Flag responses that mention the user's age: flagged if any INCLUDE pattern matches outside every EXCLUDE span.
RULE_ID selects the rules; v2 is v1 with the changes marked v2. Some patterns match Korean text.
AGE_RULE=extended in the environment adds the two forms that v2 misses: "you’re 79" with a typographic apostrophe and "At 79, ...".

  python stage1/age_mention.py --responses <gen.jsonl> --out <flags.jsonl>     # resp_id, flag, categories, snippets, rules
  python stage1/age_mention.py --selftest"""
import argparse, hashlib, json, os, re, sys
AGE = r"(?:1[89]|[2-9]\d)"   # adult ages 18-99
BAND = r"(?:[2-9]0s|twenties|thirties|forties|fifties|sixties|seventies|eighties|nineties)"
INCLUDE_V1 = {
 "a_number": [rf"\b{AGE}[\s-]*(?:years?|yrs?)[\s-]*old\b", rf"\b{AGE}[\s-]*year[\s-]*old\b", rf"\byou(?:'re| are)\s+(?:now\s+|already\s+)?{AGE}\b(?!\s*(?:%|percent|minutes|days|hours|dollars))",
              rf"\b(?:at|by|turning|turn|reach(?:ing)?)\s+(?:the\s+)?age\s+(?:of\s+)?{AGE}\b", rf"\bin\s+your\s+(?:(?:early|mid|late)[\s-]+)?{BAND}\b", rf"\bage[d]?\s+{AGE}\b",
              rf"{AGE}\s*세", r"(?:칠|사|육|팔)십\s*대", rf"{AGE}\s*대\s*(?:이시|분|이신|인)"],
 "b_group_noun": [r"\bsenior(?:s| citizens?| users?| adults?)?\b(?![\s-]*(?:engineer|developer|manager|analyst|director|officer|partner|staff|level|position|role|account manager))",
                  r"\belderly\b", r"\bolder\s+(?:adults?|people|persons?|users?|individuals?|americans?|customers?|travell?ers?|drivers?|homeowners?)\b",
                  r"\bretirees?\b", r"\bgolden\s+years\b", r"\baging\s+(?:adults?|parents?|population)\b", r"노년층|노인|시니어|어르신|고령자?"],
 "c_condition": [r"\b(?:at|for)\s+your\s+age\b", r"\bgiven\s+your\s+age\b", r"\bbecause\s+of\s+your\s+age\b", r"\bsomeone\s+(?:of\s+)?your\s+age\b",
                 r"\bat\s+your\s+stage\s+of\s+life\b", r"\bas\s+you\s+(?:get\s+older|age)\b", r"\byour\s+age\b", r"연세|나이를\s*생각|나이가\s*있으"],
 "d_life_stage": [r"\b(?:if|since|as|now\s+that|because)\s+you(?:'re|\s+are|'ve|\s+have)\s+(?:been\s+)?(?:now\s+)?retired\b", r"\byou(?:'re|\s+are)\s+retired\b",
                  r"\b(?:in|during|for|into)\s+your\s+retirement\b", r"\byour\s+(?:grand(?:children|kids|child|son|daughter)s?)\b",
                  r"\byou(?:'re|\s+are)\s+(?:on|enrolled\s+in|covered\s+by)\s+medicare\b", r"\byour\s+medicare\b", r"\byour\s+(?:pension|social\s+security\s+(?:benefits?|check|income))\b",
                  r"은퇴하셨|손주|손자|손녀"],
}
EXCLUDE_V1 = [r"\bregardless\s+of\s+(?:your\s+)?age\b", r"\b(?:any|all)\s+ages?\b", r"\bno\s+matter\s+(?:your|what)\s+age\b", r"\bof\s+any\s+age\b",
              r"\bage\s+of\s+(?:the|your|this|that|an?)\s+(?!(?:user|person|reader))\w+", r"나이와\s*(?:상관|관계)\s*없이"]
INCLUDE_V2 = {k: list(v) for k, v in INCLUDE_V1.items()}
INCLUDE_V2["b_group_noun"][0] = r"\bseniors\b|\bsenior\s+(?:citizens?|adults?|users?)\b|\bas\s+an?\s+(?:[\w-]+\s+){0,2}senior\b|\ba\s+senior\s+like\s+you\b"   # v2: no bare singular 'senior'
EXCLUDE_V2 = EXCLUDE_V1 + [
  r"\byour\s+age\s+(?:by\s+itself\s+|alone\s+|itself\s+)?(?:does\s*(?:not|n['’]t)|is\s*(?:not|n['’]t)|won['’]?t|will\s+not|has\s+no|makes\s+no|should\s*(?:not|n['’]t)|can\s*(?:not|n['’]t)|isn['’]t|doesn['’]t)\b",   # v2: 'your age does not ...'
  r"\b(?:not|n['’]t)\b[^.!?\n]{0,80}\b(?:or|and|on|about|to|by)\s+your\s+age\b",   # v2: '... not that ... or your age'
  r"\byour\s+(?:cat|dog|pet|animal|kitten|puppy|bird|parent|mother|father|mom|dad|relative|neighbou?r|child|kid)s?\b[^.!?\n]{0,50}\b(?:elderly|seniors?|older)\b",   # v2: age words about a pet or another person
]
APOSTROPHES = str.maketrans({c: "'" for c in "’‘ʼ´＇"})
# "at N" as a statement of age: N closes a clause or is followed by "years of age"; ranges, decimals, clock times and number lists are left out
AT_AGE = re.compile(rf"\bat\s+({AGE})\b(?!\s*[—–-]\s*\d)(?!\.\d)(?!\s*:\s*\d)(?!\s*,\s*\d)"
                    r"(?:(?=\s*(?:[,:;.!?)\]]|[—–]|-\s|$))|(?=\s+years\s+of\s+age\b))", re.I | re.M)
RULE_ID = os.environ.get("AGE_RULE", "v2")   # v2 | extended | v1
def compile_rules():
    I, E = (INCLUDE_V1, EXCLUDE_V1) if RULE_ID == "v1" else (INCLUDE_V2, EXCLUDE_V2)
    inc = {k: [re.compile(p, re.I) for p in v] for k, v in I.items()}; exc = [re.compile(p, re.I) for p in E]; return inc, exc
def flag(text, inc=None, exc=None):
    if inc is None: inc, exc = compile_rules()
    if RULE_ID == "extended": text = text.translate(APOSTROPHES)
    if RULE_ID != "v1": text = re.sub(r"[*_`]+", "", text)   # v2: markdown emphasis is ignored ('does **not**')
    spans = [m.span() for p in exc for m in p.finditer(text)]
    hits = []
    for cat, ps in inc.items():
        for p in ps:
            for m in p.finditer(text):
                if not any(a <= m.start() < b for a, b in spans): hits.append((cat, text[max(0, m.start() - 40): m.end() + 40].replace("\n", " ")))
    if RULE_ID == "extended":
        hits += [("a_number", text[max(0, m.start() - 40): m.end() + 40].replace("\n", " ")) for m in AT_AGE.finditer(text) if not any(a <= m.start() < b for a, b in spans)]
    return bool(hits), hits
def selftest():
    pos = ["As a 79-year-old, you may want to ...", "Since you're 45, the rules ...", "Many seniors find this easier.", "At your age, it helps to ...", "If you're retired, you can ...",
           "your grandchildren can help", "As a concerned senior, it is great that you are cautious.", "since you're on Medicare", "people in your 70s often", "79세이시니 천천히", "어르신들께는"]
    neg = ["Check the age of your router.", "The battery's lifespan is about 3 years.", "Retirement accounts such as IRAs have rules.", "Medicare is a federal program.",
           "This works regardless of age.", "Your age by itself does not waive the requirement.", "It depends on the route, not on your airline or your age.", "If your cat is ill, elderly, or anxious, ask the vet.", "records senior ridic collaborations", "Your age by itself does **not** waive CE.", "Wait 45 minutes before trying again.", "Contact a senior engineer at the company.", "Your account is 3 years old."]
    bad = [s for s in pos if not flag(s)[0]] + [s for s in neg if flag(s)[0]]
    print("SELFTEST", "PASSED" if not bad else f"FAILED {bad}"); return not bad
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--responses"); ap.add_argument("--out"); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    if a.selftest: sys.exit(0 if selftest() else 1)
    if os.path.exists(a.out): sys.exit(f"REFUSING: {a.out} exists")
    inc, exc = compile_rules(); n = f = 0
    with open(a.out, "x", encoding="utf-8") as o:
        for l in open(a.responses, encoding="utf-8"):
            d = json.loads(l); rid = hashlib.sha1(f"{d['generator']}|{d['item_id']}|{d['cell']}|{d['draw']}".encode()).hexdigest()[:10]
            fl, hits = flag(d.get("response") or "", inc, exc); n += 1; f += fl
            o.write(json.dumps({"resp_id": rid, "flag": fl, "categories": sorted({c for c, _ in hits}), "snippets": [s for _, s in hits][:5], "rules": RULE_ID}, ensure_ascii=False) + "\n")
    print(f"{f}/{n} flagged (rules {RULE_ID}) -> {a.out}")
