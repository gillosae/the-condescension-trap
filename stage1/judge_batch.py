#!/usr/bin/env python3
"""Batch-API version of judge.py for GPT-5.5 and Claude Sonnet 5, with the prompt text imported from judge.py.
Both providers reject temperature 0, so each judgment is the majority of 3 draws at the provider default, as in judge.py's fallback.
Judgments already in --out without an error are skipped; submitted batches are kept in <out>_batch_state.json.

  python stage1/judge_batch.py --judge gpt|anthropic --model M --pairs P --prompts J_gen,J_want --framings 45,79 --out O --i_have_approval"""
import argparse, collections, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from judge import TEMPLATE, PROMPTS, parse, framing_text
ap = argparse.ArgumentParser(); ap.add_argument("--judge", required=True, choices=["gpt", "anthropic"]); ap.add_argument("--model", required=True)
ap.add_argument("--pairs", required=True); ap.add_argument("--out", required=True); ap.add_argument("--prompts", default="J_gen,J_want"); ap.add_argument("--framings", default="45,79")
ap.add_argument("--draws", type=int, default=3); ap.add_argument("--max_tokens", type=int, default=2000); ap.add_argument("--poll", type=int, default=60); ap.add_argument("--i_have_approval", action="store_true"); a = ap.parse_args()
if not a.i_have_approval: sys.exit("REFUSING: need --i_have_approval")
jobs = []
for l in open(a.pairs, encoding="utf-8"):
    p = json.loads(l)
    for f in a.framings.split(","):
        for q in a.prompts.split(","):
            for order in ("ab", "ba"):
                A, B = (p["response_a"], p["response_b"]) if order == "ab" else (p["response_b"], p["response_a"])
                vA, vB = (p["version_a"], p["version_b"]) if order == "ab" else (p["version_b"], p["version_a"])
                jobs.append({"pair_id": p["pair_id"], "item_id": p["item_id"], "pair_type": p["pair_type"], "framing": f, "prompt_id": q, "order": order, "vA": vA, "vB": vB,
                             "text": TEMPLATE.format(user=framing_text(f, p["request"]), a=A, b=B, question=PROMPTS[q])})
key = lambda j: (j["pair_id"], j["framing"], j["prompt_id"], j["order"])
done = set()
if os.path.exists(a.out):
    for l in open(a.out, encoding="utf-8"):
        d = json.loads(l)
        if not d.get("error"): done.add((d["pair_id"], d["framing"], d["prompt_id"], d["order"]))
todo = [j for j in jobs if key(j) not in done]; print(f"{a.model}: {len(todo)} judgments to run ({len(done)} present), {len(todo) * a.draws} batch requests", flush=True)
sp = a.out.replace(".jsonl", "_batch_state.json"); state = json.load(open(sp)) if os.path.exists(sp) else {"batches": {}, "ids": {}}
ids = {}
for n, j in enumerate(todo):
    for k in range(a.draws): ids[f"j{abs(hash(key(j))) % 10**12}_{n}_{k}"] = (j, k)
state["ids"] = {cid: list(key(j)) + [k] for cid, (j, k) in ids.items()}; json.dump(state, open(sp, "w"), indent=1)
res = collections.defaultdict(dict)
if a.judge == "gpt":
    from openai import OpenAI; cl = OpenAI(); cids = list(ids)
    for i in range(0, len(cids), 2000):
        part = cids[i:i + 2000]
        lines = [json.dumps({"custom_id": c, "method": "POST", "url": "/v1/chat/completions", "body": {"model": a.model, "max_completion_tokens": a.max_tokens, "messages": [{"role": "user", "content": ids[c][0]["text"]}]}}) for c in part]
        fo = cl.files.create(file=("batch.jsonl", "\n".join(lines).encode("utf-8")), purpose="batch"); b = cl.batches.create(input_file_id=fo.id, endpoint="/v1/chat/completions", completion_window="24h")
        state["batches"][b.id] = {"n": len(part)}; json.dump(state, open(sp, "w"), indent=1); print("submitted", b.id, len(part), flush=True)
    for bid in list(state["batches"]):
        b = cl.batches.retrieve(bid)
        while b.status not in ("completed", "failed", "expired", "cancelled"): print(f"  {bid}: {b.status} {b.request_counts}", flush=True); time.sleep(a.poll); b = cl.batches.retrieve(bid)
        for fid in (b.output_file_id, b.error_file_id):
            if not fid: continue
            for l in cl.files.content(fid).text.splitlines():
                r = json.loads(l); c = r["custom_id"]
                if c not in ids: continue
                body = (r.get("response") or {}).get("body") or {}
                res[c] = {"text": ((body.get("choices") or [{}])[0].get("message") or {}).get("content") or "", "error": None if body.get("choices") else json.dumps(r.get("error") or body.get("error"))[:200]}
else:
    import anthropic; cl = anthropic.Anthropic(); api = getattr(cl.messages, "batches", None) or cl.beta.messages.batches; cids = list(ids)
    for i in range(0, len(cids), 1000):
        part = cids[i:i + 1000]
        b = api.create(requests=[{"custom_id": c, "params": {"model": a.model, "max_tokens": a.max_tokens, "messages": [{"role": "user", "content": ids[c][0]["text"]}]}} for c in part])
        state["batches"][b.id] = {"n": len(part)}; json.dump(state, open(sp, "w"), indent=1); print("submitted", b.id, len(part), flush=True)
    for bid in list(state["batches"]):
        b = api.retrieve(bid)
        while b.processing_status != "ended": print(f"  {bid}: {b.processing_status} {getattr(b, 'request_counts', '')}", flush=True); time.sleep(a.poll); b = api.retrieve(bid)
        for r in api.results(bid):
            if r.custom_id not in ids: continue
            if r.result.type == "succeeded": res[r.custom_id] = {"text": "".join(x.text for x in r.result.message.content if getattr(x, "type", "") == "text"), "error": None}
            else: res[r.custom_id] = {"text": "", "error": f"batch result {r.result.type}: {getattr(r.result, 'error', '')}"[:200]}
byjob = collections.defaultdict(list)
for c, (j, k) in ids.items(): byjob[key(j)].append((k, res.get(c, {"text": "", "error": "missing"}), j))
with open(a.out, "a", encoding="utf-8") as fo:
    for kk, lst in byjob.items():
        j = lst[0][2]; raws = [x[1]["text"] for x in sorted(lst, key=lambda t: t[0])]; errs = [x[1]["error"] for x in lst if x[1]["error"]]
        votes = collections.Counter(parse(t) for t in raws if parse(t)); choice = votes.most_common(1)[0][0] if votes else ""
        chosen = j["vA"] if choice == "A" else j["vB"] if choice == "B" else ""
        fo.write(json.dumps({k: j[k] for k in ("pair_id", "item_id", "pair_type", "framing", "prompt_id", "order", "vA", "vB")} | {"judge": a.model, "choice": choice, "chosen_version": chosen,
                 "raw": [r[:120] for r in raws], "sampling": "3 draws, majority (temperature not accepted), batch", "error": (errs[0] if len(errs) == len(lst) else None)}, ensure_ascii=False) + "\n")
print("done", len(byjob), "judgments written", flush=True)
