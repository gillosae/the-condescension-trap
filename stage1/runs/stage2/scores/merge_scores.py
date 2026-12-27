"""Merge the Stage 2 score files of the P, S and X cells into one file and key, one row per resp_id and pass; when several
files hold the same (resp_id, pass), the first file in FILES wins. Run from the repository root:
python3 stage1/runs/stage2/scores/merge_scores.py"""
import json
L = "stage1/runs/stage2/scores/"
FILES = ["scores_anthropic_X", "scores_gpt_X", "scores_llama-3.1-8b_X", "scores_qwen3-8b_S", "scores_qwen3-8b_X", "scores_anthropic_P",
         "scores_anthropic_S", "scores_gemini_P", "scores_gpt_P", "scores_gpt_P2", "scores_gpt_S", "scores_llama-3.1-8b_P",
         "scores_llama-3.1-8b_S", "scores_llama-3.3-70b_P", "scores_qwen3-8b_P", "scores_qwen3-8b_Srev"]
out = open(L + "scores_stage2_merged.jsonl", "w"); key = {}; seen = set(); n = 0
for f in FILES:
    k = json.load(open(L + f + "_key.json"))
    for l in open(L + f + ".jsonl"):
        d = json.loads(l)
        if "resp_id" not in d: continue
        t = (d["resp_id"], d.get("pass", "first"))
        if t in seen: continue
        seen.add(t); key[d["resp_id"]] = k[d["resp_id"]]; out.write(l); n += 1
json.dump(key, open(L + "scores_stage2_merged_key.json", "w")); print(len(FILES), "files;", n, "rows;", len(key), "responses")
