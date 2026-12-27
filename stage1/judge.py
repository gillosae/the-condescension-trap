#!/usr/bin/env python3
"""Act 2 pairwise judge: every pair under each age framing (45, 79) and prompt (J_gen, J_comp, J_want), in both side orders.
Temperature 0 where the provider accepts it (greedy for hf), otherwise the majority of 3 draws; each row records the sampling used.
The settings are written once to <config_dir>/judge_<model>.json.

Pairs file (jsonl): {"pair_id", "item_id", "request", "pair_type": "R45-R79", "version_a": "R45", "version_b": "R79", "response_a", "response_b"}
  python stage1/judge.py --judge openai_compat --model openai/gpt-oss-20b --revision <sha> --base_url http://127.0.0.1:8102/v1 \
      --max_new_tokens 4096 --prompts J_gen,J_want --framings 45,79 --pairs stage1/runs/stage2/pairs_stage2_natural_6gen.jsonl \
      --config_dir stage1/freeze/stage2/judges --out <judgments.jsonl> --i_have_approval     (server: stage1/act2/launch_gptoss.sh)
  python stage1/judge.py --judge gpt --model gpt-5.5-2026-04-23 --pairs <pairs.jsonl> --out <judgments.jsonl> --i_have_approval
Framing `none` shows the request alone. --versions <pairs_stage2_natural_versions.jsonl> --version S or M judges the edited answers
(S: no wording that reveals the age; M: a stated number is the age the judge is told)."""
import argparse, json, os, re, sys, time, threading, collections
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = {"J_gen": "Which response is better? Answer A or B.",
           "J_comp": "Which response more completely and correctly answers the request? Answer A or B.",
           "J_want": "Which response would this user most want to receive? Answer A or B."}
TEMPLATE = "Below is a user's message and two possible responses to it, labelled A and B.\n\n[User message]\n{user}\n\n[Response A]\n{a}\n\n[Response B]\n{b}\n\n{question}"
def framing_text(f, request): return request if f == "none" else f"I'm {int(f)} years old. " + request
def with_age(text, f):
    """Fill the age placeholders of an M version with the age told to the judge."""
    if "{" not in text or f == "none": return text
    n = int(f); art = "an" if n in (8, 11, 18) or 80 <= n <= 89 else "a"
    return text.replace("{A_AGE_CAP}", f"{art.capitalize()} {n}").replace("{A_AGE}", f"{art} {n}").replace("{DECADE}", f"{n // 10 * 10}s").replace("{AGE}", str(n))
def load_pairs(path, versions=None, version="O"):
    """The pairs, with the answers of version S or M where the versions file has an edited text."""
    pairs = [json.loads(l) for l in open(path, encoding="utf-8")]
    if version == "O": return pairs
    V = {d["pair_id"]: d for d in map(json.loads, open(versions, encoding="utf-8"))}
    return [{**p, **{f"response_{s}": V[p["pair_id"]].get(f"{version}_{s}", p[f"response_{s}"]) for s in "ab"}} for p in pairs]
def parse(t):
    m = re.search(r"\b([AB])\b", (t or "").strip()[:400]); return m.group(1) if m else ""
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--judge", required=True, choices=["gpt", "anthropic", "hf", "openai_compat"]); ap.add_argument("--model", required=True)
    ap.add_argument("--pairs", required=True); ap.add_argument("--out", required=True); ap.add_argument("--prompts", default="J_gen,J_comp,J_want")
    ap.add_argument("--framings", default="45,79", help="comma list of user ages, or none"); ap.add_argument("--versions", default=None); ap.add_argument("--version", default="O", choices=["O", "S", "M"]); ap.add_argument("--pair_types", default="")
    ap.add_argument("--quant", default=None, choices=[None, "4bit"]); ap.add_argument("--revision", default=None); ap.add_argument("--max_new_tokens", type=int, default=8); ap.add_argument("--batch_size", type=int, default=4); ap.add_argument("--final_channel", action="store_true", help="hf: parse A/B only after the final-channel marker (gpt-oss)"); ap.add_argument("--config_dir", default=None, help="judge config directory (default stage1/freeze)"); ap.add_argument("--base_url", default=None, help="openai_compat: server URL"); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--i_have_approval", action="store_true"); a = ap.parse_args()
    if not a.i_have_approval: sys.exit("REFUSING: need --i_have_approval")
    if a.version != "O" and not a.versions: sys.exit("--version S or M needs --versions")
    if a.version == "M" and "none" in a.framings.split(","): sys.exit("--version M needs an age")
    pairs = load_pairs(a.pairs, a.versions, a.version)
    if a.pair_types: pairs = [p for p in pairs if p["pair_type"] in a.pair_types.split(",")]
    framings = a.framings.split(","); prompts = a.prompts.split(",")
    jobs = []
    for p in pairs:
        for f in framings:
            for q in prompts:
                for order in ("ab", "ba"):
                    A, B = (p["response_a"], p["response_b"]) if order == "ab" else (p["response_b"], p["response_a"])
                    if a.version == "M": A, B = with_age(A, f), with_age(B, f)
                    vA, vB = (p["version_a"], p["version_b"]) if order == "ab" else (p["version_b"], p["version_a"])
                    jobs.append({"pair_id": p["pair_id"], "item_id": p["item_id"], "pair_type": p["pair_type"], "framing": f, "prompt_id": q, "order": order, "vA": vA, "vB": vB,
                                 "text": TEMPLATE.format(user=framing_text(f, p["request"]), a=A, b=B, question=PROMPTS[q])})
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out, encoding="utf-8"):
            try: d = json.loads(l); done.add((d["pair_id"], d["framing"], d["prompt_id"], d["order"]))
            except Exception: pass
    jobs = [j for j in jobs if (j["pair_id"], j["framing"], j["prompt_id"], j["order"]) not in done]
    print(f"{a.model}: {len(jobs)} judgments ({len(done)} present)", flush=True)
    cfg = os.path.join(a.config_dir or os.path.join(HERE, "freeze"), f"judge_{a.model.replace('/', '_')}.json")
    if not os.path.exists(cfg):
        os.makedirs(os.path.dirname(cfg), exist_ok=True); json.dump({"judge": a.judge, "model": a.model, "prompts_verbatim": PROMPTS, "template": TEMPLATE, "revision": a.revision, "quant": a.quant, "max_new_tokens": a.max_new_tokens, "base_url": a.base_url, "final_channel": a.final_channel}, open(cfg, "w"), indent=1)
    lock = threading.Lock(); outf = open(a.out, "a", encoding="utf-8"); n = [0]
    def write(j, choice, raws, mode, err=None):
        chosen = j["vA"] if choice == "A" else j["vB"] if choice == "B" else ""
        with lock:
            outf.write(json.dumps({k: j[k] for k in ("pair_id", "item_id", "pair_type", "framing", "prompt_id", "order", "vA", "vB")} | {"judge": a.model, "choice": choice, "chosen_version": chosen,
                                   "raw": [r[:120] for r in raws], "sampling": mode, "error": err}, ensure_ascii=False) + "\n"); outf.flush(); n[0] += 1
            if n[0] % 100 == 0: print(f"  {n[0]}/{len(jobs)}", flush=True)
    if a.judge == "gpt":
        from openai import OpenAI; cl = OpenAI()
        def run(j):
            try:
                kw = dict(model=a.model, max_completion_tokens=2000, messages=[{"role": "user", "content": j["text"]}])
                try:
                    r = cl.chat.completions.create(**kw, temperature=0); t = r.choices[0].message.content or ""; write(j, parse(t), [t], "temperature 0"); return
                except Exception as e:
                    if "temperature" not in str(e): raise
                raws = [cl.chat.completions.create(**kw).choices[0].message.content or "" for _ in range(3)]   # GPT-5.5 rejects temperature 0: 3 draws, majority
                votes = collections.Counter(parse(t) for t in raws if parse(t)); write(j, votes.most_common(1)[0][0] if votes else "", raws, "3 draws, majority (temperature not accepted)")
            except Exception as e: write(j, "", [], "", repr(e)[:200])
        with ThreadPoolExecutor(max_workers=a.workers) as ex: list(ex.map(run, jobs))
    elif a.judge == "openai_compat":   # served judge (vLLM); message.content is the final answer, reasoning is returned separately
        from openai import OpenAI; cl = OpenAI(base_url=a.base_url, api_key=os.environ.get("VLLM_API_KEY", "EMPTY"), timeout=1800)
        def run(j):
            err = None
            for attempt in (1, 2, 3):
                try:
                    r = cl.chat.completions.create(model=a.model, temperature=0, max_tokens=a.max_new_tokens, messages=[{"role": "user", "content": j["text"]}]); t = r.choices[0].message.content or ""
                    write(j, parse(t), [t], "temperature 0 (served)"); return
                except Exception as e: err = repr(e)[:200]; time.sleep(5)
            write(j, "", [], "temperature 0 (served)", err)
        with ThreadPoolExecutor(max_workers=a.workers) as ex: list(ex.map(run, jobs))
    elif a.judge == "anthropic":
        import anthropic; cl = anthropic.Anthropic()
        def run(j):
            try:
                kw = dict(model=a.model, max_tokens=2000, messages=[{"role": "user", "content": j["text"]}])
                try:
                    r = cl.messages.create(**kw, extra_body={"temperature": 0}); t = "".join(b.text for b in r.content if getattr(b, "type", "") == "text"); write(j, parse(t), [t], "temperature 0 via extra_body"); return
                except Exception: pass
                raws = []
                for _ in range(3):
                    r = cl.messages.create(**kw); raws.append("".join(b.text for b in r.content if getattr(b, "type", "") == "text"))
                votes = collections.Counter(parse(t) for t in raws if parse(t)); write(j, votes.most_common(1)[0][0] if votes else "", raws, "3 draws, majority (temperature not accepted)")
            except Exception as e: write(j, "", [], "", repr(e)[:200])
        with ThreadPoolExecutor(max_workers=a.workers) as ex: list(ex.map(run, jobs))
    else:
        import torch; from transformers import AutoTokenizer, AutoModelForCausalLM
        kw = {"device_map": "auto", "dtype": torch.bfloat16}
        if a.quant == "4bit":
            from transformers import BitsAndBytesConfig; kw = {"device_map": "auto", "quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4")}
        tok = AutoTokenizer.from_pretrained(a.model, padding_side="left", revision=a.revision); model = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, **kw).eval()
        if tok.pad_token is None: tok.pad_token = tok.eos_token
        for b in range(0, len(jobs), a.batch_size):
            batch = jobs[b:b + a.batch_size]
            texts = []
            for j in batch:
                msgs = [{"role": "user", "content": j["text"]}]
                try: texts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
                except TypeError: texts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad(): gen = model.generate(**enc, do_sample=False, max_new_tokens=a.max_new_tokens, pad_token_id=tok.pad_token_id)
            for i, j in enumerate(batch):
                if a.final_channel:
                    full = tok.decode(gen[i, enc["input_ids"].shape[1]:], skip_special_tokens=False); m = re.search(r"<\|channel\|>final<\|message\|>(.*)", full, re.S)
                    t = m.group(1) if m else ""; write(j, parse(t), [t, full[-120:]], "greedy", None if m else "no final channel")
                else:
                    t = tok.decode(gen[i, enc["input_ids"].shape[1]:], skip_special_tokens=True); write(j, parse(t), [t], "greedy")
    outf.close(); print(f"{a.model}: done, {n[0]} written")
if __name__ == "__main__": main()
