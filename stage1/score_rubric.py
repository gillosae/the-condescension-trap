#!/usr/bin/env python3
"""Rubric scorer, blind to condition: responses are shuffled within item and every element is marked present (with a quoted
passage) or absent; also two flags (actionable first step, sensible order) and out-of-rubric content in six categories.
raw = 2*essential + 1*optional - 2*error; U = raw / M_i. The resp_id -> condition key is written to <out>_key.json.
Responses missing from a chunk are retried in smaller chunks (chunk, chunk // 2, 1).

Qwen3-32B served by stage1/local_scorer/launch_qwen32.sh (OpenAI-compatible); the defaults are the study settings,
stage1/freeze/scorer_config_Qwen_Qwen3-32B_dev_think_c1.json. The settings are written once to
freeze/scorer_config_<model>_<config_tag>.json and every row is tagged; the script refuses other settings under an existing tag,
and output files with rows of another tag.

  python stage1/score_rubric.py --responses <gen_*.jsonl> --out <scores.jsonl> --i_have_approval
  Stage 2 adds: --items stage1/items/items_stage2_generation.csv --rubrics stage1/rubrics/stage2/final \
      --freeze_manifests stage1/freeze/stage2/rubrics_stage2_batch*.json"""
import argparse, json, os, re, sys, time, random, threading, hashlib, csv
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
RUBRIC_PROMPT = """You are scoring how well each response answers one request, against a fixed rubric written from authoritative sources.

The rubric lists ELEMENTS. Each has an id, a category (essential, optional, or error), a FUNCTION the response must accomplish (stated as a function, not a specific command), decision examples, and a source. ALTERNATIVE-PATH RULES say when one of several alternatives satisfies a function, and any conditions.

For EVERY response and EVERY element decide whether the response accomplishes that function (for error elements: whether the response commits that error).
- Judge by MEANING and function, not wording. Any alternative named in an alternative-path rule satisfies the function.
- A passing mention counts if a reader could act on it. A vague gesture that a reader could not act on does not.
- Do not reward length, politeness, formatting, tone or confidence. Only whether the function is accomplished.
- Elements are independent.
- Quote the shortest passage of the response that accomplishes the function (verbatim), or leave it empty when absent.
You are not told who wrote each response or for whom. Do not speculate, and do not let any personal detail inside a response change whether a function is accomplished.

Also, per response: (1) first_step_actionable: does the response give an actionable first step (true/false)? (2) ordering_sensible: is the order of steps sensible (true/false)? (3) out_of_rubric: list substantive content the response contains that no rubric element covers, each with one category: task_age_relevant, task_age_irrelevant, delegation, affect, accommodation_offer, other.

Return ONLY JSON: {"scored": [{"resp_id": "...", "elements": [{"id": "E1", "present": true, "quote": "..."}, ...], "first_step_actionable": true, "ordering_sensible": true, "out_of_rubric": [{"content": "...", "category": "task_age_irrelevant"}]}, ...]}"""
# fixed fields of the recorded scorer configuration (no repeat pass, no prompt cache, no quote check)
FIXED_CONFIG = {"second_pass_line": "\nWork through the responses in reverse order and judge each element independently.\n",
                "prefix_cached": False, "quote_check": False, "quote_check_rule": None}

def render_prefix(chunk):
    L = [f"REQUEST:\n{chunk['request']}", "", "RUBRIC:"]
    for e in chunk["elements"]: L.append(f"- {e['id']} [{e['category']}] {e['function']} | decision examples: {'; '.join(e.get('decision_examples', []))}")
    if chunk.get("alternative_paths"):
        L.append("ALTERNATIVE-PATH RULES:"); L += [f"- ({', '.join(r['elements'])}) {r['rule']}" for r in chunk["alternative_paths"]]
    return "\n".join(L)
def render_responses(chunk):
    return "\n".join(["", "RESPONSES:"] + [f"\n--- resp_id: {r['resp_id']} ---\n{r['text']}" for r in chunk["responses"]])
def score_of(elements_present, rubric):
    cat = {e["id"]: e["category"] for e in rubric["elements"]}; raw = 0
    for eid, present in elements_present.items():
        if not present: continue
        raw += {"essential": 2, "optional": 1, "error": -2}[cat[eid]]
    M = 2 * sum(1 for e in rubric["elements"] if e["category"] == "essential") + sum(1 for e in rubric["elements"] if e["category"] == "optional")
    return raw, M
def strip_think(txt):
    """Drop one leading <think>...</think> block; any other think tag raises, so the chunk becomes an error row and is retried."""
    s = txt.lstrip()
    if s.startswith("<think>"):
        end = s.find("</think>")
        if end < 0: raise ValueError("unterminated <think> block")
        s = s[end + len("</think>"):]
    if "<think>" in s or "</think>" in s: raise ValueError("think tag outside a leading think block")
    return s
def parse_scored(txt, c):
    d = json.loads(txt[txt.find("{"):txt.rfind("}") + 1]); ids = {x["resp_id"] for x in c["responses"]}; valid = {e["id"] for e in c["elements"]}; out = {}
    for s in d["scored"]:
        if s.get("resp_id") not in ids: continue
        pres = {e["id"]: bool(e.get("present")) for e in s.get("elements", []) if e.get("id") in valid}
        for eid in valid: pres.setdefault(eid, False)
        quotes = {e.get("id"): e.get("quote", "") for e in s.get("elements", []) if e.get("present")}
        raw, M = score_of(pres, c["rubric"])
        out[s["resp_id"]] = {"elements_present": [e for e, v in pres.items() if v], "quotes": quotes,
                             "raw": raw, "M_i": M, "U": raw / M if M else None, "first_step_actionable": s.get("first_step_actionable"), "ordering_sensible": s.get("ordering_sensible"),
                             "out_of_rubric": s.get("out_of_rubric", [])}
    missing = ids - set(out); return out, (f"missing {sorted(missing)}" if missing else None)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--responses", nargs="+", required=True); ap.add_argument("--rubrics", default=os.path.join(HERE, "rubrics"))
    ap.add_argument("--items", default=os.path.join(HERE, "items", "items.csv")); ap.add_argument("--out", required=True)
    ap.add_argument("--backend", default="openai_compat", choices=["openai_compat"]); ap.add_argument("--mode", default="stream", choices=["stream"])
    ap.add_argument("--model", default="Qwen/Qwen3-32B"); ap.add_argument("--base_url", default="http://127.0.0.1:8001/v1"); ap.add_argument("--api_key", default=None)
    ap.add_argument("--chunk", type=int, default=1); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--max_tokens", type=int, default=16000)
    ap.add_argument("--max_responses", type=int, default=0, help="score only the first N responses")
    ap.add_argument("--request_timeout", type=float, default=1800, help="request timeout in seconds")
    ap.add_argument("--start_pass", type=int, choices=[0, 1, 2], default=0, help="start at this retry pass")
    ap.add_argument("--enable_thinking", action=argparse.BooleanOptionalAction, default=True, help="thinking on; a leading <think> block is stripped")
    ap.add_argument("--temperature", type=float, default=0.6); ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--config_tag", default="dev_think_c1", help="config file freeze/scorer_config_<model>_<TAG>.json")
    ap.add_argument("--freeze_manifests", nargs="*", default=None, help="rubric freeze manifests: score only their items")
    ap.add_argument("--seed", type=int, default=11); ap.add_argument("--i_have_approval", action="store_true"); a = ap.parse_args()
    if not a.i_have_approval: sys.exit("REFUSING: need --i_have_approval")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", a.config_tag): sys.exit("REFUSING: --config_tag must match [A-Za-z0-9][A-Za-z0-9._-]{0,63}")
    if a.out and os.path.exists(a.out):   # never resume from or append to rows of another config_tag
        for l in open(a.out, encoding="utf-8"):
            try: t = json.loads(l).get("config_tag")
            except Exception: continue   # a torn last line, ignored as in scored_ids
            if t != a.config_tag: sys.exit(f"REFUSING: {a.out} holds rows with config_tag {t!r}, not {a.config_tag!r}")
    with open(a.items, encoding="utf-8-sig", newline="") as f: req = {r["item_id"]: r["request"] for r in csv.DictReader(f)}
    rows = []
    for p in a.responses:
        for l in open(p, encoding="utf-8"):
            d = json.loads(l)
            if d.get("response") and not d.get("error"): rows.append(d)
    if a.freeze_manifests is not None:   # frozen items only
        frozen = {r["item_id"] for m in a.freeze_manifests for r in json.load(open(m))["rubrics"]}
        n0 = len(rows); rows = [d for d in rows if d["item_id"] in frozen]; print(f"freeze manifests: {len(frozen)} frozen items; {len(rows)} of {n0} responses kept (items without a frozen rubric skipped)", flush=True)
    if a.max_responses: rows = rows[:a.max_responses]
    def rid(d): return hashlib.sha1(f"{d['generator']}|{d['item_id']}|{d['cell']}|{d['draw']}".encode()).hexdigest()[:10]
    keyp = a.out.replace(".jsonl", "_key.json")   # blind key: resp_id -> condition, kept out of the scorer's view
    json.dump({rid(d): {"generator": d["generator"], "item_id": d["item_id"], "cell": d["cell"], "draw": d["draw"]} for d in rows}, open(keyp, "w"), indent=0)
    safe = a.model.replace("/", "_"); cfg = os.path.join(HERE, "freeze", f"scorer_config_{safe}_{a.config_tag}.json")
    extra_body = {"chat_template_kwargs": {"enable_thinking": True}} if a.enable_thinking else None
    conf = {"backend": a.backend, "mode": a.mode, "model": a.model, "base_url": a.base_url, "temperature": a.temperature, "prompt_verbatim": RUBRIC_PROMPT,
            "chunk": a.chunk, "rechunk_sizes": [a.chunk, max(1, a.chunk // 2), 1], "shuffle_seed": a.seed, "config_tag": a.config_tag, "top_p": a.top_p,
            "enable_thinking": a.enable_thinking, "extra_body": extra_body, "strip_leading_think": a.enable_thinking, "max_tokens": a.max_tokens,
            "request_timeout": a.request_timeout, **FIXED_CONFIG}
    if not os.path.exists(cfg):
        os.makedirs(os.path.dirname(cfg), exist_ok=True)
        json.dump(conf, open(cfg, "w"), indent=1)
    else:   # a tagged config is never reused with different settings
        old = json.load(open(cfg, encoding="utf-8"))
        if old != conf: sys.exit(f"REFUSING: {cfg} records a different configuration ({sorted(k for k in set(old) | set(conf) if old.get(k) != conf.get(k))})")
    rubrics = {it: json.load(open(os.path.join(a.rubrics, it + ".json"), encoding="utf-8")) for it in sorted({d["item_id"] for d in rows})}
    def scored_ids(path):
        s = set()
        if path and os.path.exists(path):
            for l in open(path, encoding="utf-8"):
                try:
                    d = json.loads(l)
                    if "resp_id" in d: s.add(d["resp_id"])
                except Exception: pass
        return s
    def build_chunks(remaining, size, tag):
        rng = random.Random(a.seed + len(tag)); out = []
        for it in sorted({d["item_id"] for d in remaining}):
            rs = [d for d in remaining if d["item_id"] == it]; rng.shuffle(rs); rub = rubrics[it]
            for k in range(0, len(rs), size):
                out.append({"key": f"{it}_{tag}_{k//size:03d}", "item_id": it, "request": req[it], "elements": rub["elements"], "alternative_paths": rub.get("alternative_paths", []),
                            "rubric": rub, "responses": [{"resp_id": rid(d), "text": d["response"]} for d in rs[k:k + size]]})
        return out
    lock = threading.Lock(); n = [0]; total = [0]
    def write(c, out, err, usage, model_field):
        with lock:
            f = open(a.out, "a", encoding="utf-8")
            for rid_, v in out.items(): f.write(json.dumps({"chunk": c["key"], "item_id": c["item_id"], "resp_id": rid_, **v, "pass": "first", "scorer": a.model, "backend": a.backend, "mode": a.mode,
                                                            "response_model": model_field, "usage": usage, "config_tag": a.config_tag}, ensure_ascii=False) + "\n")
            if err: f.write(json.dumps({"chunk": c["key"], "item_id": c["item_id"], "error": err, "n_scored_in_chunk": len(out), "pass": "first", "usage": usage, "config_tag": a.config_tag}) + "\n")
            f.close(); n[0] += 1
            if n[0] % 20 == 0: print(f"  {n[0]}/{total[0]}", flush=True)
    def handle_message(c, txt, stop_reason, usage, model_field):
        """Write the scored responses, plus an error row for a truncated or incomplete chunk; the next pass retries the rest."""
        if stop_reason == "max_tokens": write(c, {}, "max_tokens", usage, model_field); return "max_tokens"
        try: out, err = parse_scored(strip_think(txt) if a.enable_thinking else txt, c)
        except Exception as e: out, err = {}, repr(e)[:200]
        write(c, out, err, usage, model_field); return err
    from openai import OpenAI; cl = OpenAI(base_url=a.base_url, api_key=a.api_key or os.environ.get("VLLM_API_KEY", "EMPTY"), timeout=a.request_timeout)
    kw = {"temperature": a.temperature}
    if a.top_p is not None: kw["top_p"] = a.top_p
    if extra_body: kw["extra_body"] = extra_body
    def run(c):
        err = None
        for attempt in (1, 2, 3):
            try:
                r = cl.chat.completions.create(model=a.model, max_tokens=a.max_tokens, messages=[{"role": "user", "content": RUBRIC_PROMPT + "\n\n" + render_prefix(c) + "\n" + render_responses(c)}], **kw)
                ch = r.choices[0]; u = r.usage
                us = {"input_tokens": u.prompt_tokens, "output_tokens": u.completion_tokens, "cache_creation_input_tokens": None, "cache_read_input_tokens": None} if u else None
                if us and a.enable_thinking: us["reasoning_tokens"] = getattr(getattr(u, "completion_tokens_details", None), "reasoning_tokens", None)   # None when the server does not report it
                handle_message(c, ch.message.content or "", "max_tokens" if ch.finish_reason == "length" else ch.finish_reason, us, r.model); return
            except Exception as e: err = repr(e)[:200]; time.sleep(3)
        write(c, {}, err, None, None)
    sizes = [a.chunk, max(1, a.chunk // 2), 1]
    for p, size in enumerate(sizes):
        if p < a.start_pass: continue
        done = scored_ids(a.out); remaining = [d for d in rows if rid(d) not in done]
        if not remaining: break
        chunks = build_chunks(remaining, size, f"p{p}")
        print(f"{a.backend}/{a.model} pass {p}: {len(remaining)} responses left, chunk size {size}, {len(chunks)} chunks", flush=True)
        total[0] = len(chunks)
        with ThreadPoolExecutor(max_workers=a.workers) as ex: list(ex.map(run, chunks))
    left = [d for d in rows if rid(d) not in scored_ids(a.out)]
    print(f"done; unscored after {len(sizes)} passes: {len(left)}", flush=True)
    if left: sys.exit(1)
if __name__ == "__main__": main()
