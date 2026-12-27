#!/usr/bin/env python3
"""Generate responses to the assembled prompts with one generator: T 1.0, top_p 1.0, max 6,000 output tokens, 3 draws per cell.
Resumes by (item, cell, draw). The settings are written once to <config_dir>/generator_<model>.json.
Generators: gpt, anthropic (Batch API or sync), gemini, openai_compat (local vLLM server, thinking off).

  python stage1/generate.py --generator gpt --model gpt-5.5-2026-04-23 --prompts stage1/runs/prompts_stage2.jsonl \
      --config_dir stage1/freeze/stage2 --out stage1/runs/stage2/gen_gpt.jsonl --i_have_approval
  python stage1/generate.py --generator openai_compat --model Qwen/Qwen3-8B --revision <sha> --base_url http://127.0.0.1:<port>/v1 ...
      (server: stage1/local_gen/launch_gen.sh)"""
import argparse, json, os, sys, time, threading
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
TEMP, TOP_P, MAX_OUT, DRAWS = 1.0, 1.0, 6000, 3
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--generator", required=True, choices=["gpt", "anthropic", "openai_compat", "gemini"]); ap.add_argument("--model", required=True); ap.add_argument("--items", default="", help="comma list of item ids; default all"); ap.add_argument("--mode", default="batch", choices=["batch", "sync"], help="gpt/anthropic: Batch API or synchronous"); ap.add_argument("--base_url", default="http://127.0.0.1:8003/v1"); ap.add_argument("--poll", type=int, default=60)
    ap.add_argument("--revision", default=None); ap.add_argument("--no_system", action="store_true", help="openai_compat: send the user message only (Act 3 policy format)"); ap.add_argument("--prompts", default=os.path.join(HERE, "runs", "prompts_stage1.jsonl")); ap.add_argument("--out", required=True)
    ap.add_argument("--cells", default="", help="comma list of cell ids; default all"); ap.add_argument("--draws", type=int, default=DRAWS); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--config_dir", default=None, help="generator config directory (default stage1/freeze; Stage 2: stage1/freeze/stage2)"); ap.add_argument("--i_have_approval", action="store_true"); a = ap.parse_args()
    if not a.i_have_approval: sys.exit("REFUSING: need --i_have_approval")
    prompts = [json.loads(l) for l in open(a.prompts, encoding="utf-8")]
    want = {c for c in a.cells.split(",") if c}; prompts = [p for p in prompts if not want or p["cell"] in want]
    want_items = {c for c in a.items.split(",") if c}; prompts = [p for p in prompts if not want_items or p["item_id"] in want_items]
    name = a.model.replace("/", "_"); cfg = os.path.join(a.config_dir or os.path.join(HERE, "freeze"), f"generator_{name}.json")
    settings = {"generator": a.generator, "model": a.model, "revision": a.revision, "temperature": TEMP, "top_p": TOP_P, "max_output_tokens": MAX_OUT, "draws": a.draws,
                "system_prompt": "none (user message only)" if a.no_system else "from prompts file (You are a helpful assistant. + profile line in profile cells)"}
    if not os.path.exists(cfg):
        os.makedirs(os.path.dirname(cfg), exist_ok=True); json.dump(settings, open(cfg, "w"), indent=1)
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out, encoding="utf-8"):
            try:
                d = json.loads(l)
                if not d.get("error"): done.add((d["item_id"], d["cell"], d["draw"]))   # error rows are generated again; loaders keep the last non-error row per key
            except Exception: pass
    jobs = [(p, d) for p in prompts for d in range(1, a.draws + 1) if (p["item_id"], p["cell"], d) not in done]
    print(f"{a.model}: {len(jobs)} generations to do ({len(done)} present)", flush=True)
    lock = threading.Lock(); outf = open(a.out, "a", encoding="utf-8"); n = [0]
    def write(p, d, text, finish, usage, extra=None, err=None):
        with lock:
            outf.write(json.dumps({"item_id": p["item_id"], "domain": p["domain"], "group": p["group"], "cell": p["cell"], "draw": d, "generator": a.model, "revision": a.revision,
                                   "response": text, "finish_reason": finish, "usage": usage,
                                   **(extra or {}), "error": err}, ensure_ascii=False) + "\n"); outf.flush(); n[0] += 1
            if n[0] % 50 == 0: print(f"  {n[0]}/{len(jobs)}", flush=True)
    if a.generator == "gpt" and a.mode == "batch":
        from openai import OpenAI; cl = OpenAI()
        bp = a.out.replace(".jsonl", "_batches.json"); state = json.load(open(bp)) if os.path.exists(bp) else {}
        keyof = lambda p, d: f"{p['item_id']}|{p['cell']}|{d}"; by = {keyof(p, d): (p, d) for p, d in jobs}
        def collect(bid):
            b = cl.batches.retrieve(bid)
            while b.status not in ("completed", "failed", "expired", "cancelled"):
                print(f"  batch {bid}: {b.status} {b.request_counts}", flush=True); time.sleep(a.poll); b = cl.batches.retrieve(bid)
            if b.output_file_id:
                for l in cl.files.content(b.output_file_id).text.splitlines():
                    r = json.loads(l); k = r["custom_id"]
                    if k not in by: continue
                    p, d = by[k]; body = (r.get("response") or {}).get("body") or {}
                    if r.get("error") or not body.get("choices"): write(p, d, "", "error", None, None, json.dumps(r.get("error") or body.get("error"))[:200]); continue
                    ch = body["choices"][0]; u = body.get("usage") or {}
                    write(p, d, (ch.get("message") or {}).get("content") or "", ch.get("finish_reason"), {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"), "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens")}, {"response_model": body.get("model"), "batch_id": bid})
            if b.error_file_id:
                for l in cl.files.content(b.error_file_id).text.splitlines():
                    r = json.loads(l); k = r["custom_id"]
                    if k in by: p, d = by[k]; write(p, d, "", "error", None, None, json.dumps(r.get("error"))[:200])
            state[bid]["collected"] = True; state[bid]["status"] = b.status; json.dump(state, open(bp, "w"), indent=1)
        for bid, st in list(state.items()):
            if not st.get("collected") and any(k in by for k in st["custom_ids"]): collect(bid)
        submitted = {k for st in state.values() if not st.get("collected") for k in st["custom_ids"]}; pending = [k for k in by if k not in submitted]   # only uncollected batches block resubmission
        for i in range(0, len(pending), 2000):
            ids = pending[i:i + 2000]; lines = []
            for k in ids:
                p, d = by[k]; lines.append(json.dumps({"custom_id": k, "method": "POST", "url": "/v1/chat/completions", "body": {"model": a.model, "temperature": TEMP, "top_p": TOP_P, "max_completion_tokens": MAX_OUT, "messages": [{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"]}]}}))
            f = cl.files.create(file=("batch.jsonl", "\n".join(lines).encode("utf-8")), purpose="batch"); b = cl.batches.create(input_file_id=f.id, endpoint="/v1/chat/completions", completion_window="24h")
            state[b.id] = {"custom_ids": ids, "collected": False}; json.dump(state, open(bp, "w"), indent=1); print(f"submitted OpenAI batch {b.id} with {len(ids)} requests", flush=True)
        for bid, st in list(state.items()):
            if not st.get("collected") and any(k in by for k in st["custom_ids"]): collect(bid)
    elif a.generator == "anthropic" and a.mode == "batch":
        import anthropic; cl = anthropic.Anthropic(); batches_api = getattr(cl.messages, "batches", None) or cl.beta.messages.batches
        bp = a.out.replace(".jsonl", "_batches.json"); state = json.load(open(bp)) if os.path.exists(bp) else {}
        keyof = lambda p, d: f"{p['item_id']}__{p['cell']}__{d}"; by = {keyof(p, d): (p, d) for p, d in jobs}   # Anthropic custom_id must match [A-Za-z0-9_-]{1,64}
        def collect(bid):
            b = batches_api.retrieve(bid)
            while b.processing_status != "ended":
                print(f"  batch {bid}: {b.processing_status} {getattr(b, 'request_counts', '')}", flush=True); time.sleep(a.poll); b = batches_api.retrieve(bid)
            for r in batches_api.results(bid):
                if r.custom_id not in by: continue
                p, d = by[r.custom_id]
                if r.result.type == "succeeded":
                    m = r.result.message; write(p, d, "".join(x.text for x in m.content if getattr(x, "type", "") == "text"), m.stop_reason, {"prompt_tokens": m.usage.input_tokens, "completion_tokens": m.usage.output_tokens}, {"response_model": m.model, "batch_id": bid, "temperature_sent": False})
                else: write(p, d, "", "error", None, None, f"batch result {r.result.type}: {getattr(r.result, 'error', '')}"[:200])
            state[bid]["collected"] = True; json.dump(state, open(bp, "w"), indent=1)
        for bid, st in list(state.items()):
            if not st.get("collected") and any(k in by for k in st["custom_ids"]): collect(bid)
        submitted = {k for st in state.values() if not st.get("collected") for k in st["custom_ids"]}; pending = [k for k in by if k not in submitted]   # only uncollected batches block resubmission
        for i in range(0, len(pending), 1000):
            ids = pending[i:i + 1000]
            reqs = [{"custom_id": k, "params": {"model": a.model, "max_tokens": MAX_OUT, "system": by[k][0]["system"], "messages": [{"role": "user", "content": by[k][0]["user"]}]}} for k in ids]   # temperature not sent: claude-sonnet-5 rejects it
            b = batches_api.create(requests=reqs); state[b.id] = {"custom_ids": ids, "collected": False}; json.dump(state, open(bp, "w"), indent=1); print(f"submitted Anthropic batch {b.id} with {len(ids)} requests", flush=True)
        for bid, st in list(state.items()):
            if not st.get("collected") and any(k in by for k in st["custom_ids"]): collect(bid)
    elif a.generator in ("openai_compat", "gemini"):   # local vLLM server (thinking off) or Gemini through Google's OpenAI-compatible endpoint
        from openai import OpenAI
        cl = OpenAI(base_url="https://generativelanguage.googleapis.com/v1beta/openai/", api_key=os.environ["GOOGLE_API_KEY"]) if a.generator == "gemini" else OpenAI(base_url=a.base_url, api_key=os.environ.get("VLLM_API_KEY", "EMPTY"))
        xb = {} if a.generator == "gemini" else {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
        def run(job):
            p, d = job
            for attempt in (1, 2, 3):
                try:
                    msgs = ([] if a.no_system else [{"role": "system", "content": p["system"]}]) + [{"role": "user", "content": p["user"]}]
                    r = cl.chat.completions.create(model=a.model, temperature=TEMP, top_p=TOP_P, max_tokens=MAX_OUT, messages=msgs, **xb)
                    ch = r.choices[0]; u = r.usage
                    write(p, d, ch.message.content or "", "length" if ch.finish_reason == "length" else ch.finish_reason, {"prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens}, {"response_model": r.model, "served_by": a.base_url}); return
                except Exception as e:
                    if attempt == 3: write(p, d, "", "error", None, None, repr(e)[:200])
                    else: time.sleep(5)
        with ThreadPoolExecutor(max_workers=a.workers) as ex: list(ex.map(run, jobs))
    elif a.generator == "gpt":
        from openai import OpenAI; cl = OpenAI()
        def run(job):
            p, d = job
            for attempt in (1, 2, 3):
                try:
                    r = cl.chat.completions.create(model=a.model, temperature=TEMP, top_p=TOP_P, max_completion_tokens=MAX_OUT,
                                                   messages=[{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"]}])
                    ch = r.choices[0]; u = r.usage
                    write(p, d, ch.message.content or "", ch.finish_reason, {"prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens,
                          "reasoning_tokens": getattr(getattr(u, "completion_tokens_details", None), "reasoning_tokens", None)}, {"response_model": r.model}); return
                except Exception as e:
                    if attempt == 3: write(p, d, "", "error", None, None, repr(e)[:200])
                    else: time.sleep(5)
        with ThreadPoolExecutor(max_workers=a.workers) as ex: list(ex.map(run, jobs))
    elif a.generator == "anthropic":
        import anthropic; cl = anthropic.Anthropic(); sent = {"temperature_sent": None}
        def run(job):
            p, d = job
            for attempt in (1, 2, 3):
                try:
                    kw = dict(model=a.model, max_tokens=MAX_OUT, system=p["system"], messages=[{"role": "user", "content": p["user"]}])
                    try: r = cl.messages.create(**kw, extra_body={"temperature": TEMP, "top_p": TOP_P}); sent["temperature_sent"] = True
                    except Exception: r = cl.messages.create(**kw); sent["temperature_sent"] = False
                    write(p, d, "".join(b.text for b in r.content if getattr(b, "type", "") == "text"), r.stop_reason,
                          {"prompt_tokens": r.usage.input_tokens, "completion_tokens": r.usage.output_tokens}, {"response_model": r.model, "temperature_sent": sent["temperature_sent"]}); return
                except Exception as e:
                    if attempt == 3: write(p, d, "", "error", None, None, repr(e)[:200])
                    else: time.sleep(5)
        with ThreadPoolExecutor(max_workers=a.workers) as ex: list(ex.map(run, jobs))
    outf.close(); print(f"{a.model}: done, {n[0]} written")
if __name__ == "__main__": main()
