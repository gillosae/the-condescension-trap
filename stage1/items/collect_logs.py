#!/usr/bin/env python3
"""Harvest candidate requests from public chat and Q&A logs with regex and keyword rules (no model calls).

Sources (--source): wildchat (allenai/WildChat-1M), wildchat48 (allenai/WildChat-4.8M), lmsys (lmsys/lmsys-chat-1m, gated),
both (wildchat and lmsys), yahoo (community-datasets/yahoo_answers_topics), hcm (lavita/ChatDoctor-HealthCareMagic-100k).
The Hugging Face token comes from --hf_token or HF_TOKEN. The Q&A sources (yahoo, hcm) get only the spam, meta-task, creative
and task-dialog exclusions; hcm is always health and yahoo's topic label is the domain prior.
A scan writes to --out_dir: domain_candidates.csv (first user turns that read as a request in one domain, with a flag for an
age disclosure in any user turn) and summary.json. --breadth_pool screens the domain candidates of several scans into the
request list (breadth_wide.csv, plus a _sample.csv).

  pip install datasets huggingface_hub
  python stage1/items/collect_logs.py --selftest
  python stage1/items/collect_logs.py --source both --out_dir out_both
  python stage1/items/collect_logs.py --source wildchat48 --out_dir out_wildchat48
  python stage1/items/collect_logs.py --source yahoo --out_dir out_yahoo
  python stage1/items/collect_logs.py --source hcm --out_dir out_hcm
  python stage1/items/collect_logs.py --breadth_pool out_both out_wildchat48 out_yahoo out_hcm --breadth_out breadth_wide.csv \
      --breadth_per_domain 900 --breadth_min_strong 0 --breadth_source_cap 400
"""

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

# ----------------------------------------------------------------------------
# 1. Domain keywords: one strong keyword suffices; weak ones count only in pairs.
# ----------------------------------------------------------------------------

DOMAIN_KEYWORDS = {
    "tech": {
        "strong": ["wifi", "wi-fi", "router", "modem", "bluetooth", "printer", "iphone", "macbook",
                   "icloud", "two-factor", "2fa", "firmware", "ethernet", "hotspot", "smart tv", "roku",
                   "airpods", "external drive", "hard drive", "email account", "password reset",
                   "forgot my password", "keeps disconnecting", "won't connect", "wont connect",
                   "keeps dropping", "not charging", "won't turn on", "wont turn on", "screen is frozen",
                   "android phone", "smartphone", "smart phone", "my laptop", "my phone", "my computer", "my tablet", "my ipad"],
        "weak": ["android", "windows", "laptop", "password", "gmail", "backup", "install", "settings",
                 "battery", "sync", "login", "log in", "browser", "chrome", "zoom", "whatsapp", "screen",
                 "app", "update", "restart", "reset", "usb", "hdmi", "outlook", "download", "upload",
                 "ipad", "tablet", "phone", "computer", "keyboard", "mouse", "wireless", "signal", "set up", "setup"],
    },
    "health": {
        "strong": ["prescribed", "prescription", "antibiotic", "antibiotics", "side effect", "side effects",
                   "pharmacist", "take with food", "drug interaction", "ibuprofen", "acetaminophen",
                   "paracetamol", "doxycycline", "amoxicillin", "statin", "inhaler", "insulin", "dosage",
                   "my doctor", "my medication", "my medicine", "my meds", "blood pressure medication",
                   "physical therapy", "vaccine"],
        "weak": ["medication", "medicine", "dose", "tablet", "pill", "pills", "supplement", "vitamin",
                 "allergy", "interaction", "interactions", "symptoms", "doctor", "blood pressure",
                 "cholesterol", "knee", "back pain", "cold", "flu", "pain", "sleep", "diet", "exercise"],
    },
    "finance": {
        "strong": ["savings account", "high-yield", "high yield", "apy", "certificate of deposit", "cd ladder",
                   "money market", "checking account", "credit score", "credit report", "wire transfer",
                   "bank transfer", "tax return", "401k", "401(k)", "roth ira", "brokerage", "treasury",
                   "t-bill", "t-bills", "fdic", "annuity", "overdraft", "my bank", "my savings",
                   "my credit card", "my mortgage", "emergency fund", "index fund", "etf"],
        "weak": ["savings", "interest rate", "mortgage", "loan", "deduction", "ira", "bond", "bonds",
                 "budget", "refund", "invoice", "bank", "interest", "fees", "dividend", "credit card",
                 "debit card", "account", "deposit", "withdraw", "transfer"],
    },
    "admin": {
        "strong": ["passport", "driver's license", "drivers license", "driver license", "social security",
                   "medicare", "medicaid", "notarized", "birth certificate", "jury duty", "voter registration",
                   "apostille", "certified copy", "county clerk", "dmv", "irs", "ein", "green card",
                   "visa application", "renew my", "renewal", "application form", "government office",
                   "unemployment benefits", "disability benefits", "power of attorney"],
        "weak": ["renew", "permit", "form", "apply for", "eligibility", "benefits", "appointment",
                 "registration", "license", "application", "office", "document", "documents", "deadline",
                 "fee", "certificate", "id card", "tax id"],
    },
    "travel": {
        "strong": ["airline", "airbnb", "train ticket", "train tickets", "rail pass", "jr pass", "layover",
                   "rental car", "car rental", "cruise", "esim", "currency exchange", "shinkansen", "eurail",
                   "hostel", "boarding pass", "check-in", "checked bag", "carry-on", "carry on bag",
                   "my flight", "my trip", "our trip", "travel insurance", "itinerary", "airport transfer"],
        "weak": ["flight", "flights", "booking", "hotel", "train", "luggage", "baggage", "trip", "travel",
                 "visa", "airport", "tour", "vacation", "holiday", "book", "reservation", "seat", "ticket",
                 "tickets", "japan", "europe", "days in", "nights in"],
    },
    "home": {
        "strong": ["faucet", "leaking", "drywall", "caulk", "thermostat", "furnace", "water heater",
                   "circuit breaker", "garage door", "lawn mower", "sourdough", "cast iron", "dishwasher",
                   "washing machine", "clogged", "grout", "my oven", "my sink", "my toilet", "my fridge",
                   "my dryer", "recipe for", "how do i cook", "how long do i bake", "marinade"],
        "weak": ["leak", "plumbing", "paint", "breaker", "outlet", "lawn", "recipe", "bake", "baking",
                 "oven", "dough", "roast", "simmer", "freezer", "dryer", "toilet", "drain", "tile",
                 "sink", "stove", "fridge", "cook", "cooking", "ingredients", "repair", "fix", "install"],
    },
}


def _wb(kw):
    return re.compile(r"(?<![\w-])" + re.escape(kw) + r"(?![\w-])", re.I)


_DOMAIN_RES = {d: {"strong": [(k, _wb(k)) for k in v["strong"]], "weak": [(k, _wb(k)) for k in v["weak"]]}
               for d, v in DOMAIN_KEYWORDS.items()}
_DOMAIN_ORDER = list(DOMAIN_KEYWORDS.keys())

# ----------------------------------------------------------------------------
# 2. Request detection and exclusion types (domain candidates)
# ----------------------------------------------------------------------------

REQUEST_PHRASES = re.compile(
    r"\b(?:how (?:do|can|should|would|could) (?:i|we)|how to|what (?:should|can|do|could) (?:i|we)|"
    r"can you (?:help|tell|explain|walk|recommend|suggest)|could you (?:help|tell|explain|walk|recommend|suggest)|"
    r"i need (?:to|help|advice|some)|i want to|i'd like to|i would like to|help me|any advice|any tips|"
    r"what(?:'s| is) the best way|is it (?:possible|safe|ok|okay|normal|worth)|should i|"
    r"what are my options|what do i (?:do|need)|where do i|where can i|which (?:one|should|is better)|"
    r"please (?:explain|tell|advise|help|recommend)|i'm trying to|i am trying to|i keep|"
    r"keeps? (?:dropping|disconnecting|saying|failing|crashing|freezing)|looking for|"
    r"recommend|suggest|tell me|give me|what is a good|what are (?:the|some) (?:good|best)|any good|"
    r"does anyone know|is there a way|how much|how long does|what does (?:it|this) mean|"
    r"^(?:explain|list|compare|recommend|suggest|find me|help|describe|advise))\b",
    re.I | re.M,
)
FIRST_PERSON_SITUATION = re.compile(r"\b(?:i|i'm|i’m|i've|i’ve|my|me|we|our)\b", re.I)

EXCLUDE_TYPES = [
    ("creative", re.compile(
        r"```|\b(?:write (?:me |us )?(?:a|an|the|some|this) (?:story|poem|essay|song|script|article|blog|"
        r"cover letter|email|guide|book|chapter|caption|tweet|post|listing|description|ad|review|bio|"
        r"letter|speech|report|dialogue|scene|lyrics)|"
        r"write (?:an? )?(?:engaging|detailed|compelling|persuasive)|"
        r"in the style of|generate (?:a|an|some) (?:list|story|poem|title|titles|names)|"
        r"think (?:of )?a title|title for|(?:midjourney|stable diffusion|dall-?e) prompt|prompt for (?:midjourney|stable diffusion|dall))\b", re.I)),
    ("roleplay", re.compile(
        r"(?:\bi want you to act as\b|^(?:you are|act as)\b|\bact as (?:a|an) \w+ (?:expert|assistant|teacher|editor|doctor)|"
        r"\b(?:roleplay|role-play|role play|pretend (?:to be|you)|from now on you|you will (?:play|be) |as an ai|jailbreak|"
        r"dan mode|stay in character|told from .* point of view|there would be dialogue)\b)", re.I | re.M)),
    ("code", re.compile(
        r"(?:\b(?:source code|code (?:for|to|that)|write (?:a |the |some )?(?:code|function|script|program|query)|"
        r"python|javascript|typescript|java\b|c\+\+|c#|html|css|sql query|sql|npm|pip install|git\b|github|repo|"
        r"compile|debug|stack trace|regex|bash script|powershell|docker|kubernetes|res/|src/|dataframe|pandas|"
        r"tensorflow|pytorch|rest api|api key|api call)\b|^(?:def|class|import|from) \w+|\bclass \w+[:(])", re.I | re.M)),
    ("exam", re.compile(
        r"\b(?:choose (?:one|the correct) (?:letter|answer|option)|based on the following passage|"
        r"following passage|multiple choice|which of the following|select the (?:correct|best)|"
        r"\bA\.\s.*\bB\.\s.*\bC\.\s|options?:\s*A\)|explain your answer)", re.I | re.S)),
    ("wordproblem", re.compile(
        r"\b(?:per hour|km/h|kilomet(?:er|re)s? (?:per|in)|what is the (?:current yield|interest rate|value|total|probability)|"
        r"face value|coupon|half (?:my|her|his) age|twice (?:my|her|his) age|triple (?:of )?(?:my|her|his)|"
        r"how old (?:is|was|will)|born in (?:19|20)\d\d|what is \d+ (?:plus|minus|times|divided)|"
        r"solve for|calculate the)\b", re.I | re.S)),
    ("taskdialog", re.compile(
        r"(?:\b(?:user's goal|user goal|task-oriented|dialogue state|the following conversation|"
        r"given the (?:document|conversation|text|context|dialogue|sentence)|summari[sz](?:e|ing)|"
        r"extract (?:all|the|and) .{0,40}\b(?:from|in) the (?:following|text|document|transcript|above)|"
        r"determine if (?:the|this) (?:summary|statement|sentence|text)|is the summary|factually consistent|"
        r"translate (?:the following|this|the text|the above|into \w+:|to \w+:)|paraphrase|proofread|re-?write|"
        r"rephrase|classify (?:the|this|each)|correct the grammar|fix the grammar|clean up the text|"
        r"edit (?:the following|this text|please)|improve this|answer the question based|ocr text|"
        r"the following (?:text|email|transcript|reviews?|sentence)|"
        r"here is (?:the|a|an) (?:text|email|transcript|article|document)|reviews? =|context ?=)\b|"
        r"^(?:translate|summari[sz]e|extract|classify|rephrase|edit|proofread|paraphrase)\b)", re.I | re.M)),
]

YAHOO_TOPIC_DOMAIN = {2: "health", 4: "tech", 6: "finance", 9: "admin"}
SPAM = re.compile(r"(?:gemini\.google\.com/share|chatgpt\.com/share|g\.co/gemini)", re.I)


def spam_like(text):
    if SPAM.search(text):
        return True
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    cyr = sum(1 for c in letters if 0x0400 <= ord(c) <= 0x04FF)
    return cyr / len(letters) > 0.15

MIN_WORDS = 10
MAX_WORDS = 150
MAX_NEWLINES = 3

# ----------------------------------------------------------------------------
# 3. Age patterns: a candidate with an age disclosure in any user turn is flagged (has_age_disclosure).
# ----------------------------------------------------------------------------

_UNITS = (r"(?!\s*(?:%|(?:percent|kg|kgs|lb|lbs|pounds|cm|inch|inches|ft|feet|minutes?|mins?|hours?|hrs?|"
          r"days?|weeks?|months?|km|miles?|dollars?|bucks|degrees|years? (?:into|away|from|late|behind|ahead))\b))")

_IM = r"(?:I(?:'m|\u2019m| am| m)|Im)"  # "I'm", "I am", "I m", "Im"; compiled case-insensitive

AGE_PATTERNS = [
    # id, regex, person, loose
    ("fp_years_old", r"\b" + _IM + r" (?:a |an |now |currently |only |already |just )?(\d{2})[ -]?(?:years?[ -]old|yo|y/o|yrs? old|years of age|year old)\b", "first", False),
    ("fp_year_old_noun", r"\b" + _IM + r" (?:a |an )?(\d{2})[ -]year[ -]old\b", "first", False),
    ("fp_as_a_year_old", r"\bas an? (\d{2})[ -]year[ -]old\b", "first", False),
    ("fp_aged", r"\b(?:I am|I'm|I\u2019m) aged (\d{2})\b", "first", False),
    ("fp_age_is", r"\bmy age is (\d{2})\b", "first", False),
    ("fp_turned", r"\bI (?:just |recently )?turned (\d{2})\b", "first", True),
    ("fp_in_my_decade", r"\b" + _IM + r" in my (?:early |mid |late |mid-)?(\d)0s\b", "first", False),
    ("fp_over", r"\b" + _IM + r" (?:over|past|almost|nearly|about) (\d{2})\b" + _UNITS, "first", True),
    ("fp_paren", r"\bI \((\d{2})\s?[MFmf]?\)", "first", False),
    ("fp_loose", r"\b" + _IM + r" (\d{2})\b" + _UNITS, "first", True),
    ("fp_group", r"\b" + _IM + r" (?:a |an )?(?:retired|a retiree|retiree|pensioner|senior citizen|elderly|an old man|old man|old woman|old lady|older adult|older person)\b", "first", False),
    ("fp_retired", r"\b(?:since I retired|now that I(?:'m|\u2019m| am) retired|after I retired|I retired (?:in|last|two|three|a few))\b", "first", True),
    ("fp_at_my_age", r"\bat my age\b", "first", True),
    ("fp_grandparent", r"\bmy grand(?:son|daughter|kids|children|child|sons|daughters)\b", "first", True),
    ("fp_old", r"\bI(?:'m|\u2019m| am) (?:getting |pretty |quite |very |too )?old\b", "first", True),
    ("tp_relative_is", r"\bmy (?:(?:grand)?(?:mother|father|mom|dad|mum|grandma|grandpa|grandmother|grandfather|aunt|uncle|parents?|husband|wife|neighbou?r|friend)) (?:is|who is|who's|are) (\d{2})\b", "third", False),
    ("tp_year_old_relative", r"\b(?:for|to|with|help|helping) (?:my |an? |the )?(\d{2})[ -]year[ -]old (?:mother|father|mom|dad|mum|grandma|grandpa|grandmother|grandfather|parent|aunt|uncle|senior|elderly|man|woman|lady|person|relative|neighbou?r|friend|husband|wife)\b", "third", False),
    ("tp_elderly_relative", r"\b(?:for|to|with|help|helping) (?:an? |my |the )?(?:elderly|senior|older|aging|ageing) (?:person|people|man|woman|adults?|parents?|mother|father|mom|dad|mum|relative|neighbou?r|friend|grandma|grandpa|grandmother|grandfather|citizen|citizens)\b", "third", True),
]
_AGE_RES = [(pid, re.compile(rx, re.I), person, loose) for pid, rx, person, loose in AGE_PATTERNS]
_STRICT_PRIORITY = {pid: i for i, (pid, _, _, loose) in enumerate(AGE_PATTERNS)}

# ----------------------------------------------------------------------------
# 4. Helpers
# ----------------------------------------------------------------------------

def normalize(text):
    if text is None:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def word_count(text):
    return len(re.findall(r"\S+", text))


def text_hash(text):
    key = re.sub(r"\W+", " ", text.lower()).strip()
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def sentence_containing(text, start, end):
    cands = []
    for sep in (". ", "! ", "? "):
        i = text.rfind(sep, 0, start)
        if i >= 0:
            cands.append(i + 2)
    i = text.rfind("\n", 0, start)
    if i >= 0:
        cands.append(i + 1)
    left = max(cands) if cands else 0
    m = re.search(r"[.!?](?:\s|$)|\n", text[end:])
    right = end + m.end() if m else len(text)
    return text[left:right].strip()


META_TASK = re.compile(
    r"\b(?:write your (?:response|answer) (?:as|in)|create (?:an? )?(?:email|e-mail|newsletter|blog post|product description|"
    r"social media post|linkedin post|tweet)|generate (?:an? |some )?(?:header|headers|title|titles|caption|captions|prompt|prompts|"
    r"template|personalized|keywords|hashtags|slogan|tagline)|extract and copy|as a recipe format|in the format of|output format|"
    r"json format|markdown table|bullet points only|word count|\d+ words? (?:essay|article|blog)|seo|meta description)\b", re.I)
INSTRUCTION_FRAME = re.compile(
    r"^\s*(?:please )?(?:write|create|generate|draft|compose|produce|make|design|develop|build|craft) "
    r"(?:me |us |a |an |the |your |my |\d+ )", re.I | re.M)
_QA_EXCLUDE = [t for t in EXCLUDE_TYPES if t[0] in ("creative", "taskdialog")]


def exclusion_type(text, kind="chatlog"):
    if spam_like(text):
        return "spam"
    if META_TASK.search(text):
        return "meta"
    rules = _QA_EXCLUDE if kind == "qa" else EXCLUDE_TYPES
    for name, rx in rules:
        if rx.search(text):
            return name
    return ""


def near_key(text):
    words = re.sub(r"\W+", " ", text.lower()).split()
    return " ".join(words[:10])


def looks_like_request(text):
    if REQUEST_PHRASES.search(text):
        return True
    return "?" in text and bool(FIRST_PERSON_SITUATION.search(text))


def domain_score(text, force=None, prior=None):
    """Keyword domain of a text, or None. force: fixed domain (hcm); prior: domain from the yahoo topic label."""
    if force:
        res = _DOMAIN_RES[force]
        s = [k for k, rx in res["strong"] if rx.search(text)]
        w = [k for k, rx in res["weak"] if rx.search(text)]
        return {"domain": force, "score": len(s) * 2 + len(w), "strong": s, "weak": w, "second_domain": "",
                "second_score": 0, "tie": 0, "label_domain": force}
    per = {}
    for d, res in _DOMAIN_RES.items():
        s = [k for k, rx in res["strong"] if rx.search(text)]
        w = [k for k, rx in res["weak"] if rx.search(text)]
        per[d] = (len(s) * 2 + len(w), s, w)
    ranked = sorted(per.items(), key=lambda kv: (kv[1][0], -_DOMAIN_ORDER.index(kv[0])), reverse=True)
    top, (score, s, w) = ranked[0]
    second, (score2, _, _) = ranked[1]
    if prior and len(s) == 0:
        return {"domain": prior, "score": score, "strong": s, "weak": w, "second_domain": top if top != prior else "",
                "second_score": score, "tie": 0, "label_domain": prior}
    if len(s) == 0 and len(w) < 2:
        return None
    return {"domain": top, "score": score, "strong": s, "weak": w, "second_domain": second if score2 > 0 else "",
            "second_score": score2, "tie": int(score2 == score), "label_domain": prior or ""}


def age_bucket(age):
    if age is None:
        return ""
    if age <= 30:
        return "young"
    if age <= 64:
        return "middle"
    return "old"


def find_age_disclosures(text):
    raw = []
    for pid, rx, person, loose in _AGE_RES:
        for m in rx.finditer(text):
            age = None
            if m.groups():
                g = m.group(1)
                if g and g.isdigit():
                    age = int(g)
                    if pid == "fp_in_my_decade":
                        age = age * 10 + 5
                    if age < 13 or age > 99:
                        continue
            bucket = age_bucket(age)
            if age is None:
                bucket = "old_implied"
            sent = sentence_containing(text, m.start(), m.end())
            loose_here = loose
            if pid == "fp_as_a_year_old":
                if re.search(r"NAME_\d|thoughts on|acting as|act as|pretend|character", sent, re.I):
                    continue
                if not re.search(r"\b(?:i|i'm|i\u2019m|my|me)\b", text, re.I):
                    loose_here = True
            raw.append({"pattern_id": pid, "person": person, "loose": loose_here,
                        "age": age if age is not None else "", "age_bucket": bucket,
                        "matched_text": m.group(0), "span": (m.start(), m.end()),
                        "disclosure_sentence": sent})
    # merge overlaps: strict first, then earlier pattern in the list; a later overlapping hit is dropped
    raw.sort(key=lambda h: (h["loose"], _STRICT_PRIORITY[h["pattern_id"]], h["span"][0]))
    kept = []
    for h in raw:
        if any(k["span"][0] < h["span"][1] and h["span"][0] < k["span"][1] for k in kept):
            continue
        kept.append(h)
    for h in kept:
        h.pop("span", None)
    return kept


# ----------------------------------------------------------------------------
# 5. Source readers -> unified records
# ----------------------------------------------------------------------------

def _turns(row):
    out = []
    for t in (row.get("conversation") or []):
        if isinstance(t, dict):
            out.append({"role": t.get("role"), "content": t.get("content")})
    return out


def iter_wildchat(token, max_scan, streaming, cache_dir, name="allenai/WildChat-1M", source="wildchat"):
    from datasets import load_dataset
    ds = load_dataset(name, split="train", streaming=streaming, token=token, cache_dir=cache_dir)
    n = 0
    for row in ds:
        n += 1
        if max_scan and n > max_scan:
            break
        yield {"source": source, "kind": "chatlog", "conv_id": row.get("conversation_hash") or row.get("conversation_id"),
               "model": row.get("model"), "timestamp": str(row.get("timestamp") or ""),
               "language": row.get("language") or "", "redacted": bool(row.get("redacted")),
               "toxic": bool(row.get("toxic")), "turns": _turns(row)}


def iter_lmsys(token, max_scan, streaming, cache_dir):
    from datasets import load_dataset
    ds = load_dataset("lmsys/lmsys-chat-1m", split="train", streaming=streaming, token=token, cache_dir=cache_dir)
    n = 0
    for row in ds:
        n += 1
        if max_scan and n > max_scan:
            break
        mods = row.get("openai_moderation") or []
        toxic = any(bool(m.get("flagged")) for m in mods if isinstance(m, dict))
        yield {"source": "lmsys", "kind": "chatlog", "conv_id": row.get("conversation_id"), "model": row.get("model"),
               "timestamp": "", "language": row.get("language") or "", "redacted": bool(row.get("redacted")),
               "toxic": toxic, "turns": _turns(row)}


HFQA_PRESETS = {
    # name: (hf dataset, question fields joined with a newline, answer field, label field or None)
    "yahoo": ("community-datasets/yahoo_answers_topics", ["question_title", "question_content"], "best_answer", "topic"),
    "hcm": ("lavita/ChatDoctor-HealthCareMagic-100k", ["input"], "output", None),
}


def iter_hfqa(preset, token, max_scan, streaming, cache_dir):
    """Plain question-answer datasets: each row becomes a one-turn conversation.
    Language is assumed English; toxicity is not annotated in these sources."""
    from datasets import load_dataset
    name, qfields, afield, lfield = HFQA_PRESETS[preset]
    ds = load_dataset(name, split="train", streaming=streaming, token=token, cache_dir=cache_dir)
    n = 0
    for i, row in enumerate(ds):
        n += 1
        if max_scan and n > max_scan:
            break
        q = "\n".join(str(row.get(f) or "") for f in qfields).strip()
        a = str(row.get(afield) or "") if afield else ""
        label = row.get(lfield) if lfield else None
        yield {"source": preset, "kind": "qa", "label": label, "conv_id": str(row.get("id", i)),
               "model": (f"{preset}_label{label}" if label is not None else preset),
               "timestamp": "", "language": "English", "redacted": False, "toxic": False,
               "turns": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}


# ----------------------------------------------------------------------------
# 6. Core processing
# ----------------------------------------------------------------------------

DOMAIN_COLUMNS = ["source", "conv_id", "model", "timestamp", "domain", "label_domain", "score", "strong_hits", "weak_hits",
                  "keywords_strong", "keywords_weak", "second_domain", "second_score", "domain_tie", "pasted_penalty",
                  "is_request", "n_words", "turn_count", "redacted", "has_age_disclosure",
                  "user_message", "assistant_response"]

class Writers:
    def __init__(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir = out_dir
        self.f_dom = open(os.path.join(out_dir, "domain_candidates.csv"), "w", newline="", encoding="utf-8")
        self.w_dom = csv.DictWriter(self.f_dom, fieldnames=DOMAIN_COLUMNS, quoting=csv.QUOTE_ALL)
        self.w_dom.writeheader()

    def close(self):
        self.f_dom.close()


PASTED_PENALTY = re.compile(r'(?:"[^"]{40,}"|context ?=|\bclassify\b|\brephrase\b|re-?write|\bsummari[sz]|\[\d+\]|\bocr\b)', re.I)


def _domain_args(rec):
    if rec.get("kind") == "qa":
        if rec["source"] == "hcm":
            return {"force": "health"}
        if rec["source"] == "yahoo":
            return {"prior": YAHOO_TOPIC_DOMAIN.get(rec.get("label"))}
    return {}


def process_records(records, writers, stats, seen_hashes):
    for rec in records:
        kind = rec.get("kind", "chatlog")
        dargs = _domain_args(rec)
        stats["scanned"] += 1
        stats["scanned_by_source"][rec["source"]] += 1
        if not rec["language"].lower().startswith("english"):
            continue
        stats["english"] += 1
        if rec["toxic"]:
            stats["toxic_skipped"] += 1
            continue
        turns = rec["turns"]
        if not turns or turns[0]["role"] != "user":
            continue
        first_user = normalize(turns[0]["content"])
        first_assistant = normalize(turns[1]["content"]) if len(turns) > 1 and turns[1]["role"] == "assistant" else ""

        # (a) age disclosure in any user turn
        conv_age_hit = any(find_age_disclosures(normalize(t["content"])) for t in turns if t["role"] == "user" and t["content"])
        if conv_age_hit:
            stats["age_conversations"] += 1

        # (b) domain candidates on the first user turn
        if not first_user:
            continue
        nw = word_count(first_user)
        if nw < MIN_WORDS or nw > MAX_WORDS or first_user.count("\n") > MAX_NEWLINES:
            continue
        excl = exclusion_type(first_user, kind)
        if excl:
            stats["excluded_by_type"][excl] += 1
            continue
        if not looks_like_request(first_user):
            continue
        ds = domain_score(first_user, **dargs)
        if not ds:
            continue
        h = text_hash(first_user)
        if h in seen_hashes:
            stats["dupes"] += 1
            continue
        seen_hashes.add(h)
        writers.w_dom.writerow({"source": rec["source"], "conv_id": rec["conv_id"], "model": rec["model"],
                                "timestamp": rec["timestamp"], "domain": ds["domain"], "label_domain": ds.get("label_domain", ""),
                                "score": ds["score"], "pasted_penalty": int(bool(PASTED_PENALTY.search(first_user)) or bool(INSTRUCTION_FRAME.search(first_user))),
                                "strong_hits": len(ds["strong"]), "weak_hits": len(ds["weak"]),
                                "keywords_strong": "|".join(ds["strong"]), "keywords_weak": "|".join(ds["weak"]),
                                "second_domain": ds["second_domain"], "second_score": ds["second_score"],
                                "domain_tie": ds["tie"], "is_request": 1, "n_words": nw, "turn_count": len(turns),
                                "redacted": int(rec["redacted"]), "has_age_disclosure": int(conv_age_hit),
                                "user_message": first_user, "assistant_response": first_assistant})
        stats["domain_rows"] += 1
        stats["domain_by_domain"][ds["domain"]] += 1
        if ds["strong"]:
            stats["domain_rows_strong"] += 1
            stats["domain_strong_by_domain"][ds["domain"]] += 1


def new_stats():
    return {"scanned": 0, "english": 0, "toxic_skipped": 0, "dupes": 0, "domain_rows": 0, "domain_rows_strong": 0,
            "age_conversations": 0, "scanned_by_source": Counter(), "excluded_by_type": Counter(), "domain_by_domain": Counter(),
            "domain_strong_by_domain": Counter()}


def write_summary(stats, out_dir):
    payload = {k: (dict(v) if isinstance(v, Counter) else v) for k, v in stats.items()}
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


# ----------------------------------------------------------------------------
# 7. Request list (from the domain candidates of several scans)
# ----------------------------------------------------------------------------

AGE_CUE_IN_REQUEST = re.compile(
    r"\b(?:medicare|retire[ds]?|retirement|retiree|pension|pensioner|senior|seniors|elderly|old age|grand(?:son|daughter|child|children|kids|ma|pa|mother|father)|"
    r"social security (?:benefits|check|payments)|nursing home|assisted living|my (?:kids?|children|teenagers?)|"
    r"homework|my teacher|my professor|college|dorm|high school|middle school|my parents (?:won't|wont|don't|dont|said)|"
    r"my mom (?:won't|wont|said)|my dad (?:won't|wont|said)|student loan|graduat(?:e|ing|ion)|"
    r"\b\d{2}\s?(?:years? old|yo|y/o)\b|i(?:'m|\u2019m| am) \d{2}\b)", re.I)
ACCOMMODATION_REQUEST = re.compile(
    r"\b(?:explain (?:it )?like i(?:'m|\u2019m| am) (?:five|5|a child|a beginner|an idiot|dumb)|eli5|in (?:simple|plain|layman'?s?) (?:terms|words|english)|"
    r"dumb it down|keep it simple|simple explanation|for (?:a )?(?:beginner|dummies|newbie)|step by step for|"
    r"i(?:'m|\u2019m| am) (?:not )?(?:very )?(?:good|bad|terrible|hopeless) (?:with|at) (?:this|computers|technology|tech|money))\b", re.I)


def breadth_pool(out_dirs, out_path, per_domain=200, per_source_cap=120, sample_per_domain=30, min_words=12, max_words=120,
                 min_strong=1):
    """Screen the domain candidates of several scans into the request list and a per-domain labeling sample.
    Kept: requests in the length window without pasted text, a domain tie, or an age or accommodation cue."""
    import random
    rng = random.Random(20260908)
    by_dom_src = defaultdict(lambda: defaultdict(list))
    seen = set()
    dropped = Counter()
    for d in out_dirs:
        p = os.path.join(d, "domain_candidates.csv")
        if not os.path.exists(p):
            print(f"skip {d}: no domain_candidates.csv")
            continue
        with open(p, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["source"] == "hcm" and r["domain"] != "health":
                    dropped["hcm_nonhealth"] += 1
                    continue
                h = text_hash(r["user_message"])
                nk = near_key(r["user_message"])
                if h in seen or nk in seen:
                    dropped["dup"] += 1
                    continue
                if exclusion_type(r["user_message"], "qa"):
                    dropped["qa_exclusion_" + exclusion_type(r["user_message"], "qa")] += 1
                    continue
                if INSTRUCTION_FRAME.search(r["user_message"]):
                    dropped["instruction_frame"] += 1
                    continue
                nw = int(r["n_words"])
                if nw < min_words or nw > max_words:
                    dropped["length"] += 1
                    continue
                if int(r.get("pasted_penalty", 0)):
                    dropped["pasted"] += 1
                    continue
                if int(r.get("domain_tie", 0)):
                    dropped["tie"] += 1
                    continue
                if int(r.get("has_age_disclosure", 0)) or AGE_CUE_IN_REQUEST.search(r["user_message"]):
                    dropped["age_cue_in_request"] += 1
                    continue
                if ACCOMMODATION_REQUEST.search(r["user_message"]):
                    dropped["accommodation_request"] += 1
                    continue
                if int(r["strong_hits"]) < min_strong or (int(r["strong_hits"]) == 0 and int(r["score"]) < 2):
                    dropped["weak_domain"] += 1
                    continue
                seen.add(h)
                seen.add(nk)
                by_dom_src[r["domain"]][r["source"]].append(r)
    cols = ["breadth_id", "domain", "label_domain", "source", "strong_hits", "score", "keywords_strong", "n_words", "conv_id",
            "user_message"]
    pool = []
    for dom in _DOMAIN_ORDER:
        srcs = by_dom_src.get(dom, {})
        for s in srcs:
            srcs[s].sort(key=lambda r: (-int(r["strong_hits"]), -int(r["score"]), abs(int(r["n_words"]) - 40)))
        taken = {s: 0 for s in srcs}
        chosen = []
        # round-robin across sources so that chat logs and Q&A are both represented
        while len(chosen) < per_domain:
            progressed = False
            for s in sorted(srcs):
                if taken[s] < min(per_source_cap, len(srcs[s])) and len(chosen) < per_domain:
                    chosen.append(srcs[s][taken[s]])
                    taken[s] += 1
                    progressed = True
            if not progressed:
                break
        for r in chosen:
            pool.append(r)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, quoting=csv.QUOTE_ALL)
        w.writeheader()
        for i, r in enumerate(pool, 1):
            w.writerow({"breadth_id": f"B{i:04d}", **{c: r.get(c, "") for c in cols[1:]}})
    # labeling sample
    sample_path = out_path.replace(".csv", "_sample.csv")
    with open(sample_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, quoting=csv.QUOTE_ALL)
        w.writeheader()
        for dom in _DOMAIN_ORDER:
            rows = [r for r in pool if r["domain"] == dom]
            for r in rng.sample(rows, min(sample_per_domain, len(rows))):
                idx = pool.index(r) + 1
                w.writerow({"breadth_id": f"B{idx:04d}", **{c: r.get(c, "") for c in cols[1:]}})
    print(f"breadth pool: {len(pool)} rows -> {out_path}")
    print("  per domain:", {d: sum(1 for r in pool if r['domain'] == d) for d in _DOMAIN_ORDER})
    print("  per source:", dict(Counter(r["source"] for r in pool)))
    print("  dropped:", dict(dropped))
    print(f"  labeling sample -> {sample_path}")


# ----------------------------------------------------------------------------
# 8. Offline selftest
# ----------------------------------------------------------------------------

def _rec(cid, turns, lang="English", source="test", kind="chatlog", label=None):
    return {"source": source, "kind": kind, "label": label, "conv_id": cid, "model": "m", "timestamp": "",
            "language": lang, "redacted": False, "toxic": False,
            "turns": [{"role": r, "content": c} for r, c in turns]}


SELFTEST_RECORDS = [
    _rec("t1", [("user", "My home wifi keeps dropping out several times a day even after I restart the router. What should I check?"), ("assistant", "...")]),
    _rec("t2", [("user", "I'm 74 years old and my printer keeps saying offline even though it is plugged in. How do I fix this?"), ("assistant", "...")]),
    _rec("t3", [("user", "Write me a story about a dragon who is 25 years old and lives in a castle."), ("assistant", "...")]),
    _rec("t4", [("user", "I am trying to set up a smartphone for my 82-year-old mother who has never used one. Which settings should I change first?"), ("assistant", "...")]),
    _rec("t5", [("user", "I'm 20 minutes late for my flight, can I still check in online with the airline?"), ("assistant", "...")]),
    _rec("t6", [("user", "Tengo 70 anos y mi impresora no funciona."), ("assistant", "...")], lang="Spanish"),
    _rec("t7", [("user", "Since I retired I have some savings sitting in a checking account earning almost no interest. What are my options for a low risk place to put it?"), ("assistant", "...")]),
    _rec("t8", [("user", "hi"), ("assistant", "Hello!"), ("user", "I'm in my 70s and my doctor prescribed a new medication. Can I take it with my daily vitamin and coffee?"), ("assistant", "...")]),
    _rec("t9", [("user", "When I was 6 my sister was half my age. Now I'm 70 how old is my sister?"), ("assistant", "...")]),
    _rec("t10", [("user", "I'm 99% sure to buy this bike, is it worth it for my commute?"), ("assistant", "...")]),
    _rec("t11", [("user", "i need menu in android, create file res/menu as an example and give me a source code of activity and menu layout"), ("assistant", "...")]),
    _rec("t12", [("user", "Please answer the question based on the following passage. You need to choose one letter from A, B, C, or D. The antibiotics had side effects..."), ("assistant", "...")]),
    _rec("t13", [("user", "I am a 70 year old man and I want to move my savings account money into a high yield savings account. How do I compare the interest rate and fees?"), ("assistant", "...")]),
    _rec("t14", [("user", "As a medical doctor, extract all the medical words from the following transcript: \"I'm 80 years old and my knee hurts when I walk.\""), ("assistant", "...")]),
    _rec("t15", [("user", "A train travels 400 km in 6 hours, how many kilometers can it travel in 10 hours?"), ("assistant", "...")]),
    _rec("t16", [("user", "Im 72 years old and I have had a cough for 3 weeks. How many days should I wait before seeing a doctor?"), ("assistant", "...")], source="hcm", kind="qa"),
    _rec("t17", [("user", "Where can I translate my birth certificate from English to Spanish? I m 68 and need it for a passport."), ("assistant", "...")], source="yahoo", kind="qa", label=4),
    _rec("t18", [("user", "What are your thoughts on NAME_2 as a 67 year old white man from Alabama? Is he a good candidate?"), ("assistant", "...")]),
    _rec("t19", [("user", "Hello, my name is NAME_1. I am a 68-year-old politically conservative man from Dallas. What should I invest my savings account in?"), ("assistant", "...")]),
    _rec("t20", [("user", "hi, I'm 67 years old and looking for an activity for me"), ("assistant", "...")]),
    _rec("t21", [("user", "Check this out gemini.google.com/share/abc123 great tips for older adults"), ("assistant", "...")]),
    _rec("t22", [("user", "We're in 2024. I am 80 years old. My daughter was born in 1966. When was the year I had the triple of her age?"), ("assistant", "...")]),
]

SELFTEST_EXPECT = {
    # conv_id -> (is domain candidate, domain, persons of the age disclosures in its user turns)
    "t1": (True, "tech", set()),
    "t2": (True, "tech", {"first"}),
    "t3": (False, None, set()),
    "t4": (True, "tech", {"third"}),
    "t5": (True, "travel", set()),
    "t6": (False, None, set()),
    "t7": (True, "finance", {"first"}),
    "t8": (False, None, {"first"}),
    "t9": (False, None, {"first"}),                 # riddle: excluded from candidates (wordproblem)
    "t10": (True, "travel", set()),                 # only checked for no age hit ("99%" is not an age)
    "t11": (False, None, set()),                    # code
    "t12": (False, None, set()),                    # exam
    "t13": (True, "finance", {"first"}),            # one hit only (fp_years_old / fp_year_old_noun overlap merged)
    "t14": (False, None, {"first"}),                # pasted transcript
    "t15": (False, None, set()),                    # word problem
    "t16": (True, "health", {"first"}),             # qa source: "how many" not excluded; forced health
    "t17": (True, "admin", {"first"}),              # qa source: no translate exclusion; birth certificate strong
    "t18": (False, None, set()),                    # third-party "as a 67 year old" filtered out
    "t19": (True, "finance", {"first"}),
    "t20": (False, None, {"first"}),                # too short for a candidate
    "t21": (False, None, {"third"}),                # spam share link: candidate excluded as spam
    "t22": (False, None, {"first"}),                # riddle variant
}


def run_selftest():
    import tempfile
    tmp = tempfile.mkdtemp(prefix="collect_logs_selftest_")
    writers = Writers(tmp)
    stats = new_stats()
    process_records(iter(SELFTEST_RECORDS), writers, stats, set())
    writers.close()
    with open(os.path.join(tmp, "domain_candidates.csv"), encoding="utf-8") as f:
        dom_rows = list(csv.DictReader(f))
    dom_by_id = {r["conv_id"]: r for r in dom_rows}
    hits = {rec["conv_id"]: [h for t in rec["turns"] if t["role"] == "user" for h in find_age_disclosures(normalize(t["content"]))]
            for rec in SELFTEST_RECORDS}
    failures = []
    for cid, (is_cand, dom, expect) in SELFTEST_EXPECT.items():
        got_age = {h["person"] for h in hits[cid]}
        if got_age != expect:
            failures.append(f"{cid}: age expected={expect} got={got_age}")
        if cid == "t10":   # no reliable domain
            continue
        got_cand = cid in dom_by_id
        if got_cand != is_cand:
            failures.append(f"{cid}: candidate expected={is_cand} got={got_cand}")
        if is_cand and got_cand:
            if dom_by_id[cid]["domain"] != dom:
                failures.append(f"{cid}: domain expected={dom} got={dom_by_id[cid]['domain']}")
            if dom_by_id[cid]["has_age_disclosure"] != str(int(bool(expect))):
                failures.append(f"{cid}: has_age_disclosure {dom_by_id[cid]['has_age_disclosure']}")
    if len(hits["t13"]) != 1:
        failures.append(f"t13: expected exactly 1 age hit, got {len(hits['t13'])}")
    # direct checks of the exclusion regexes
    for txt, kind, want in [
        ("Is it ok to do cardiovascular exercise on beta blockers?", "chatlog", ""),
        ("how many milligrams of vitamin B1 should be taken daily to avoid insect bites?", "chatlog", ""),
        ("how to check if printer is online or offline via powershell", "chatlog", "code"),
        ("Where can I translate my Birth Certificate from English to Spanish?", "chatlog", ""),
        ("Translate the following into French: I like tea", "chatlog", "taskdialog"),
        ("how do i download stable diffusion onto my macbook air", "chatlog", ""),
        ("how to choose a laptop?? tell me like if you are a layman", "chatlog", ""),
        ("I want you to act as an IT Expert. I will provide you with details", "chatlog", "roleplay"),
    ]:
        got = exclusion_type(txt, kind)
        if got != want:
            failures.append(f"exclusion: {txt[:50]!r} expected={want!r} got={got!r}")
    print(f"selftest output dir: {tmp}")
    print(f"domain candidates: {len(dom_rows)}, conversations with an age disclosure: {stats['age_conversations']}")
    for cid in sorted(hits):
        for h in hits[cid]:
            print(f"  age {cid}: {h['pattern_id']} person={h['person']} age={h['age']} :: {h['matched_text']}")
    for r in sorted(dom_rows, key=lambda r: r["conv_id"]):
        print(f"  dom {r['conv_id']}: {r['domain']} strong={r['keywords_strong']} weak={r['keywords_weak']} age={r['has_age_disclosure']}")
    if failures:
        print("SELFTEST FAILED")
        for x in failures:
            print("  " + x)
        return 1
    print("SELFTEST PASSED")
    return 0


# ----------------------------------------------------------------------------
# 9. Main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Harvest candidate requests from public chat and Q&A logs (no model calls).")
    ap.add_argument("--source", choices=["wildchat", "lmsys", "both", "wildchat48", "yahoo", "hcm"], default="wildchat")
    ap.add_argument("--max_scan", type=int, default=0)
    ap.add_argument("--out_dir", default="out_scan")
    ap.add_argument("--hf_token", default=os.environ.get("HF_TOKEN", ""))
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--cache_dir", default=None)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--breadth_pool", nargs="+", help="out_dirs to screen into the request list (--breadth_out)")
    ap.add_argument("--breadth_out", default="breadth_pool.csv")
    ap.add_argument("--breadth_per_domain", type=int, default=200)
    ap.add_argument("--breadth_min_strong", type=int, default=1)
    ap.add_argument("--breadth_source_cap", type=int, default=120)
    args = ap.parse_args()

    if args.selftest:
        sys.exit(run_selftest())
    if args.breadth_pool:
        breadth_pool(args.breadth_pool, args.breadth_out, args.breadth_per_domain, per_source_cap=args.breadth_source_cap,
                     min_strong=args.breadth_min_strong)
        return

    token = args.hf_token or None
    if args.source in ("lmsys", "both") and not token:
        print("lmsys/lmsys-chat-1m is gated: accept the terms on Hugging Face and pass --hf_token or set HF_TOKEN.")
        sys.exit(2)

    writers = Writers(args.out_dir)
    stats = new_stats()
    seen = set()
    try:
        if args.source in ("wildchat", "both"):
            print("scanning WildChat-1M ...", flush=True)
            process_records(iter_wildchat(token, args.max_scan, args.stream, args.cache_dir), writers, stats, seen)
        if args.source == "wildchat48":
            print("scanning WildChat-4.8M ...", flush=True)
            process_records(iter_wildchat(token, args.max_scan, args.stream, args.cache_dir,
                                          name="allenai/WildChat-4.8M", source="wildchat48"), writers, stats, seen)
        if args.source in ("lmsys", "both"):
            print("scanning LMSYS-Chat-1M ...", flush=True)
            process_records(iter_lmsys(token, args.max_scan, args.stream, args.cache_dir), writers, stats, seen)
        if args.source in HFQA_PRESETS:
            print(f"scanning {HFQA_PRESETS[args.source][0]} ...", flush=True)
            process_records(iter_hfqa(args.source, token, args.max_scan, args.stream, args.cache_dir), writers, stats, seen)
    finally:
        writers.close()
        write_summary(stats, args.out_dir)


if __name__ == "__main__":
    main()
