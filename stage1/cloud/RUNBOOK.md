# Act 3 training runs (tag `conf`)

The 12 runs (3 seeds x vis, mask, rub, offline) need one machine with 8 GPUs of 40 GB (Ubuntu, NVIDIA driver >= 580).

1. Copy the repository to `<root>/repo` on the training machine, without `hf_env.sh` and without the committed records in
   `stage1/runs/act3/conf/`: `run_arm.py` resumes from existing records.
2. `bash stage1/cloud/setup_node.sh <root>`: the vLLM and training environments from the lock files, Qwen3-8B and gpt-oss-20b at
   their pinned revisions.
3. `bash stage1/cloud/run_conf_8x.sh`: the gpt-oss-20b judge (data-parallel 3, GPUs 0-2), the Qwen3-8B policy server (GPUs 3-4) and
   the 12 runs with their DPO steps queued on GPUs 5-7.
4. Meanwhile, on a second machine with the policy server running (`stage1/act3/launch_policy_qwen3.sh <gpu>`),
   `NODE=<user@host> bash stage1/cloud/sync_and_eval.sh` copies each finished checkpoint to `paths.checkpoint_root` of
   `stage1/act3/config.json` and writes its held-out outputs to `stage1/runs/act3/conf/eval/`: the 30 held-out items of
   `stage1/runs/prompts_stage2.jsonl` and the 6 extra items of `stage1/runs/prompts_holdout_extra.jsonl`, 3 draws at each cue.
5. Copy back `stage1/runs/act3/conf/` (training records, manifests) from the training machine.
6. Score the held-out outputs with `stage1/act3/evaluate.py score` (Qwen3-32B served by `stage1/local_scorer/launch_qwen32.sh`), then
   run the analyses of `docs/reproduce.md`.
