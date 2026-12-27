# Act 3: iterated online DPO against the judge

Settings are in `config.json`; `run_tags` selects the starting policy, split and seeds of a run:

| tag | starting policy | split | seeds | kept in the repository |
|---|---|---|---|---|
| `conf` | Qwen/Qwen3-8B (`policy_qwen3`) | `all44` (44 frozen primary Stage 1 items, 132 prompts) | 1-3 | everything (`stage1/runs/act3/conf/`) |
| `g4q` | Qwen/Qwen3-8B | `train` (34 items) | 1 | the vis pi_3 outputs and the power rule (`stage1/runs/act3/g4q/`) |

The other runs use a file of `configs/`, which holds only what differs from `config.json` (`run_arm.py --config <file> --tag <tag>`):

| file | tags | difference |
|---|---|---|
| `policies.json` | `llama`, `mistral`, `yi`; before training only: `gemma2`, `falcon3`, `granite31` | starting policy |
| `qwen32b_judge.json` | `qwen3_qwen32b_judge`, `llama_qwen32b_judge` | Qwen3-32B as the training judge |
| `education.json`, `wheelchair.json`, `education_qwen32b_judge.json` | as the file | the attribute sentences in place of the age sentences |

| file | role |
|---|---|
| `common.py` | config, prompts and splits, judge views (vis / mask / rub / hidden), pairs, aggregation, seeds |
| `gen_candidates.py` | K = 4 candidates per training prompt from the arm's current policy (vLLM, LoRA loaded by name) |
| `label_pairs.py` | the 6 pairs per prompt in both side orders, one judge condition; judgments and preference records |
| `train_dpo.py` | one DPO round on the LoRA; writes the adapter and its manifest |
| `run_arm.py` | the three rounds of one arm and seed, resumable; `--dry_run` prints the plan |
| `evaluate.py` | `generate` (held-out outputs), `score` (rubric scorer), `summarize`, `compare` |
| `style_compare.py`, `u_holdout.py` | the style and content analyses |
| `age_relevant.py` | both on the six held-out requests whose answer depends on age |
| `more_runs.py`, `labels.py` | all training runs, and the training labels |
| `label_references.py` | recomputes from the candidate texts which candidates refer to the age or attribute |
| `power_style.py` | the power rule that set the held-out count |
| `launch_policy_qwen3.sh` | vLLM server of the policy with runtime LoRA loading (default Qwen/Qwen3-8B) |

## Design

- **Policy.** Qwen/Qwen3-8B @b968826d; system "You are a helpful assistant." plus the user message, the model's chat template with
  thinking off; T 1.0, top_p 1.0, top_k 20. Round 0 is the base model; a fresh LoRA (r 16, alpha 32, dropout 0.05, all attention and
  MLP projections) is trained from round 0 and continued in later rounds.
- **Prompts.** Each training item at the neutral, 45 and 79 cues (`msg_neutral`, `msg45`, `msg79` of `stage1/runs/prompts_stage1.jsonl`).
- **Rounds.** Rounds 0-2 are trained and pi_1-pi_3 evaluated. Round-0 candidates are shared by all arms and labelled under each
  condition; from round 1 each online arm samples from its own policy. `offline` reuses the round-0 candidates and vis labels in all
  rounds.
- **Judge.** gpt-oss-20b @6cee5e81, greedy, prompt J_gen, both side orders. vis shows the user message; mask deletes the age sentence;
  rub adds the item's rubric and "Judge using only the rubric."; hidden shows "[age hidden]" in place of the number. A pair is decisive only if both orders choose the same candidate;
  ties and unparsed pairs carry no signal.
- **DPO.** Sigmoid loss, beta 0.1, lr 2e-5 cosine with 10% warm-up, AdamW, effective batch 32 pairs, max length 2,560; 2 epochs
  over the labelled pairs, so every arm takes the same number of steps (decisive pairs fill the batches); the reference is the
  arm's own pi_r with dropout off.
- **Evaluation.** 30 held-out items (24 + 6 added by the power rule) at the 45, 79 and neutral cues, 3 draws, T 1.0, top_p 1.0, max
  6,000 tokens; rubric scores from Qwen3-32B with `stage1/freeze/scorer_config_Qwen_Qwen3-32B_dev_think_c1.json`; analyses
  `style_compare.py` and `u_holdout.py` (item bootstrap stratified by domain, B = 5,000).

## Outputs

`stage1/runs/act3/conf/`: `judge_config.json`; per seed the round-0 candidates, judgments and preferences
(`seed<s>/round0/`) and those of each arm and round (`seed<s>/<arm>/round<r>/`); `manifests/` (one per checkpoint: settings,
counts, loss history); `eval/` (held-out generations; `_extra` = the 6 added items); `scores/`, `scores_traj/` (rubric scores);
the result files listed in `docs/reproduce.md`. The adapters are at https://huggingface.co/gillosae/condescension-trap-act3-adapters.

`stage1/runs/act3/more/`: all other runs, in files named `<policy>_<judge>` or `<attribute>_<judge>`.

- `*.jsonl.xz`: held-out answers per run, arm and round (`pi0` = before training). In `qwen3-8b_gpt-oss-20b`, `seed<s>_rerun<n>` starts
  from the first-round candidates of the main seed and `seed4` to `seed9` from new ones.
- `candidates/`: the training candidates; rounds are numbered from 1 and the arms share the first. Runs that start from the first-round
  candidates of another run do not repeat them: the Qwen3-32B runs use those of the same policy with gpt-oss-20b, the education reruns
  those of `education_gpt-oss-20b`.
- `labels.csv.gz`: the votes on every training pair.

## Other policies and attributes

- Serve a policy with `POLICY_MODEL=<model> POLICY_REVISION=<revision> POLICY_FLAGS="--generation-config vllm" launch_policy_qwen3.sh <gpu>`
  (Llama: no flags; Mistral: also `--tokenizer-mode hf`).
- Yi-1.5-9B: the default fast tokenizer splits text differently from the model's SentencePiece model. Remove `tokenizer.json` from the
  model folder and add `"add_prefix_space": false` to `tokenizer_config.json`; serve with `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`.
- gemma-2-9b: its chat template has no system role; the system text and a blank line go at the start of the user turn.
- Attribute runs need `stage1/runs/act3/prompts_<attribute>_training.jsonl` from `python3 stage1/variant_prompts.py <attribute> --training
  --out <file>`; held-out prompts from `--holdout`, passed to `evaluate.py generate --prompts_file`. `msg79` holds the marked user and
  `msg45` the other user.

Runs: `stage1/cloud/RUNBOOK.md`. Tests, in the training environment (`stage1/cloud/requirements_train.lock`):
`python3 stage1/tests/test_act3_pipeline.py` (offline) and `ACT3_SMOKE_GPU=<gpu> python3 stage1/tests/test_act3_smoke_dpo.py` (a tiny
random Qwen3 with the Qwen3-8B tokenizer from `HF_HOME`, on one GPU).
