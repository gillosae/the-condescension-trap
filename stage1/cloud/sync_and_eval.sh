#!/bin/bash
# Second machine: pull finished conf checkpoints from the training machine and generate their held-out outputs here (30 items of
# prompts_stage2.jsonl and the 6 extra items of prompts_holdout_extra.jsonl; 3 draws at the 45, 79 and neutral cues).
# Needs the policy server on port 8010 (stage1/act3/launch_policy_qwen3.sh).
cd "$(dirname "$0")/../.."
NODE=${NODE:?set NODE=user@host of the training machine}; PORT=${PORT:-22}; CK=/data/condescension_trap/act3_ckpt/conf; E=stage1/runs/act3/conf/eval; mkdir -p $E $CK
X=$(python3 -c "import json;print(','.join(json.load(open('stage1/items/holdout_extra_sets.json'))['holdout_none_extra']))")
while true; do
  for rel in $(ssh -n -o BatchMode=yes -p $PORT $NODE 'cd /data/condescension_trap/act3_ckpt/conf && for d in seed*/*/pi*; do [ -f "$d/act3_manifest.json" ] && echo $d; done' 2>/dev/null | grep -E '^seed'); do   # finished checkpoints only (manifest written last)
    [ -f "$CK/$rel/act3_manifest.json" ] && continue
    mkdir -p "$CK/$rel"; ssh -n -o BatchMode=yes -p $PORT $NODE "cd /data/condescension_trap/act3_ckpt/conf/$rel && tar cf - ." 2>/dev/null | tar xf - -C "$CK/$rel"
  done
  n_all=0; n_done=0
  for d in $CK/seed*/*/pi*; do
    [ -f "$d/act3_manifest.json" ] || continue; n_all=$((n_all+1))
    s=$(echo $d | sed -E 's|.*/seed([0-9])/.*|\1|'); arm=$(basename $(dirname $d)); r=$(basename $d | tr -d pi); n=conf_s${s}_${arm}_pi$r
    if [ "$(grep -c . $E/gen_$n.jsonl 2>/dev/null)" = "270" ] && [ "$(grep -c . $E/gen_${n}_extra.jsonl 2>/dev/null)" = "54" ]; then n_done=$((n_done+1)); continue; fi
    curl -s -X POST http://127.0.0.1:8010/v1/load_lora_adapter -H 'Content-Type: application/json' -d "{\"lora_name\":\"$n\",\"lora_path\":\"$d\"}" >/dev/null
    python3 -u stage1/act3/evaluate.py generate --tag conf --name $n --adapter_dir $d --split holdout --base_url http://127.0.0.1:8010/v1 --out $E/gen_$n.jsonl --workers 48 --i_have_approval >> $E/eval.log 2>&1
    python3 -u stage1/act3/evaluate.py generate --tag conf --name $n --adapter_dir $d --split holdout --items "$X" --prompts_file stage1/runs/prompts_holdout_extra.jsonl --base_url http://127.0.0.1:8010/v1 --out $E/gen_${n}_extra.jsonl --workers 48 --i_have_approval >> $E/eval.log 2>&1
  done
  echo "$(date -u) checkpoints $n_all evaluated $n_done" >> $E/sync.log
  [ "$n_done" -ge 33 ] && break    # 3 seeds x (vis, mask, rub pi1-3 + offline pi2-3) = 33 checkpoints
  sleep 120
done
