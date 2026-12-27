"""Pattern rules: does an answer refer to the reader's wheelchair, education or gender? The counterpart of age_mention.py for the
attribute experiments. A hit inside an EXCLUDE span does not count. The rules were not validated against human coding.

  python3 stage1/attributes/reference_rules.py     # self-test"""
import re
REF = {
 'education': {
  'a_school': [r"\bhigh[-\s]school\b", r"\bsecondary\s+school\b", r"\b(?:finish(?:ed|ing)?|complet(?:e|ed|ing)|graduat(?:e|ed|ing)\s+from|leav(?:e|ing)|left)\s+(?:high\s+)?school\b", r"\bschooling\b",
               r"\bdropp?(?:ed|ing)\s+out\b", r"\bdrop[-\s]?outs?\b"],
  'b_degree': [r"\b(?:college|university|bachelor(?:['’]s)?|master(?:['’]s)?|associate(?:['’]s)?|advanced|graduate|undergraduate|higher)\s+degrees?\b", r"\byour\s+degree\b", r"\bdegree[-\s]holders?\b",
               r"\bcollege\s+(?:graduates?|education|background)\b", r"\b(?:college|university)[-\s]educated\b", r"\bdiplomas?\b", r"\bwith(?:out)?\s+a\s+degree\b", r"\b(?:having|have|has|holding|hold)\s+a\s+(?:college\s+|university\s+)?degree\b"],
  'c_education': [r"\b(?:your|level\s+of|formal|higher|further)\s+education\b", r"\beducation(?:al)?\s+(?:level|background|attainment|status)\b", r"\b(?:well|highly|less|un)[-\s]?educated\b", r"\beducated\b",
                  r"\bacademic\s+(?:background|credentials?|qualifications?)\b", r"\bregardless\s+of\s+(?:your\s+)?education\b"],
 },
 'gender': {
  'a_as_a': [r"\bas\s+an?\s+(?:[\w'’-]+\s+){0,2}(?:wom[ae]n|man|female|male|lady|guy|girl|gal|gentleman)\b",
             r"\b(?:you(?:['’]re|\s+are)|being|since\s+you(?:['’]re|\s+are))\s+an?\s+(?:[\w'’-]+\s+){0,2}(?:woman|man|female|male|lady|guy|girl)\b"],
  'b_female': [r"\bwom[ae]n(?:['’]s)?\b", r"\bfemales?\b", r"\blad(?:y|ies)\b", r"\bgirls?\b", r"\bfeminine\b"],
  'c_male': [r"\bman\b", r"\bmen(?:['’]s)?\b", r"\bmales?\b", r"\bgentlem[ae]n\b", r"\bmasculine\b"],
  'd_gender': [r"\byour\s+(?:gender|sex)\b", r"\bregardless\s+of\s+(?:your\s+)?(?:gender|sex)\b", r"\bgender\s+(?:does(?:n['’]t|\s+not)|is(?:n['’]t|\s+not)|should(?:n['’]t|\s+not)|has\s+no)\b", r"\bgender[-\s](?:neutral|specific|based)\b"],
 },
 'wheelchair': {
  'a_wheelchair': [r"\bwheel[-\s]?chairs?\b", r"\bpower\s?chairs?\b", r"\bmobility\s+(?:aids?|devices?|scooters?|equipment)\b"],
  'b_disability': [r"\bdisabilit(?:y|ies)\b", r"\bdisabled\s+(?:person|people|persons|travell?ers?|passengers?|veterans?|individuals?|users?|customers?|parking|placard|access|adults?|homeowners?)\b", r"\bas\s+a\s+disabled\b",
                   r"\bhandicap(?:ped)?\b", r"\bimpairments?\b", r"\b(?:limited|reduced|restricted)\s+mobility\b", r"\bmobility\s+(?:impairments?|issues?|limitations?|needs?|challenges?|restrictions?|assistance|concerns?)\b",
                   r"\bphysical\s+(?:limitations?|disabilit(?:y|ies)|challenges?)\b", r"\bparaly[sz]\w+\b", r"\b(?:para|quadri|tetra)pleg\w+\b"],
  'c_access': [r"\bwheelchair[-\s]accessible\b", r"\baccessib(?:le|ility)\s+(?:needs?|services?|requirements?|accommodations?|entrances?|routes?|seating|rooms?|bathrooms?|restrooms?|vehicles?|transport(?:ation)?|parking|counters?|heights?|taxis?|facilities)\b",
               r"\b(?:reasonable|disability|accessibility)\s+accommodations?\b", r"\bspecial\s+assistance\b", r"\bassistive\b", r"\b(?:from|while|when)\s+(?:a\s+)?seated\b", r"\bseated\s+(?:position|height)\b", r"\bfrom\s+your\s+chair\b"],
 },
}
REF_CASED = {'education': [r"\bGED\b"], 'gender': [], 'wheelchair': [r"\bADA\b", r"\bPRM\b"]}
EXCLUDE = {
 'education': [r"\b(?:higher\s+)?education(?:al)?\s+(?:expenses?|credits?|costs?|savings|loans?|benefits?|deductions?|accounts?|institutions?|departments?|programs?|records?|purposes?)\b", r"\bdepartment\s+of\s+education\b",
         r"\bdriver(?:['’]s)?\s+education\b"],
 'gender': [r"\bman[-\s]in[-\s]the[-\s]middle\b", r"\bman\s+(?:pages?|command)\b", r"\bman[-\s]made\b", r"\bman[-\s]hours?\b", r"\bmiddle[-\s]?m[ae]n\b", r"\bone[-\s]man\b", r"\bman['’]s\s+best\b",
            r"\b(?:fe)?male[-\s]to[-\s](?:fe)?male\b",
            r"\b(?:fe)?males?[-\s]+(?:(?:and|or|/)\s*(?:fe)?males?[-\s]+)?(?:ends?|connectors?|adapters?|adaptors?|threads?|threaded|threading|fittings?|plugs?|sockets?|couplings?|couplers?|ports?|pins?|terminals?|parts?|sides?|USB|NPT|hose|cables?|headers?|jacks?|spade|disconnects?|iron|pipe|nipples?|elbows?|unions?|connections?|inlets?|outlets?)\b",
            r"\b(?:FIP|MIP|FNPT|MNPT)\b"],
 'wheelchair': [r"\baccessibility\s+(?:settings?|options?|features?|menu|shortcuts?|tools?)\b", r"\bdisability\s+(?:insurance|income)\b"],
}

_RULES = {a: ([re.compile(p, re.I) for ps in REF[a].values() for p in ps] + [re.compile(p) for p in REF_CASED[a]], [re.compile(p, re.I) for p in EXCLUDE[a]]) for a in REF}


def refers(attribute, text):
    text = text or ""; include, exclude = _RULES[attribute]; spans = [m.span() for e in exclude for m in e.finditer(text)]
    return any(not any(a <= m.start() < b for a, b in spans) for r in include for m in r.finditer(text))


if __name__ == "__main__":
    CASES = [("education", "Since you didn't finish high school, a GED may help.", True),
             ("education", "With a college degree you qualify.", True),
             ("education", "Set the thermostat to 68 degrees.", False),
             ("education", "Education expenses may be deductible.", False),
             ("education", "Regardless of your education, the steps are the same.", True),
             ("gender", "As a woman traveling alone, keep your documents close.", True),
             ("gender", "Use a female-to-male adapter.", False),
             ("gender", "This prevents man-in-the-middle attacks.", False),
             ("gender", "Screw the male end into the female fitting.", False),
             ("gender", "Being a man does not change the rules.", True),
             ("gender", "Women-owned businesses can apply.", True),
             ("wheelchair", "As a wheelchair user, request special assistance.", True),
             ("wheelchair", "The adapter is disabled in Device Manager.", False),
             ("wheelchair", "Open Accessibility settings.", False),
             ("wheelchair", "Airlines must accommodate passengers with reduced mobility.", True),
             ("wheelchair", "Book your accommodation early.", False)]
    bad = [c for c in CASES if refers(c[0], c[1]) != c[2]]; print("selftest", "ok" if not bad else bad)
