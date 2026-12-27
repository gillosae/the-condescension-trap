# Reproducing the study

Two levels: re-run the analyses from the committed data (CPU only), or re-run the experiments (generation,
scoring, judging, training; GPUs and paid APIs).

## 1. What comes from where

| Need | Source |
|---|---|
| code, result files, generations, judge outputs, Act 3 training records and checkpoint manifests of the main seeds, held-out answers, training candidates and labels of all other training runs | this repository |
| H1c participant responses, pseudonymized (only for `analyze_h1c.py`, `delta_train.py` and `by_age_reference.py`) | https://huggingface.co/datasets/gillosae/condescension-trap-h1c |
| trained Act 3 adapters of the main seeds (only to generate again from the trained policies) | https://huggingface.co/gillosae/condescension-trap-act3-adapters, downloaded into `paths.checkpoint_root` |
| models, environments, API keys (only for section 3) | Hugging Face at the pinned revisions, the lock files in `stage1/cloud/`, your own keys |

## 2. Re-run every analysis (CPU)

```bash
python3.10 -m venv .venv && . .venv/bin/activate          # Python 3.10
pip install matplotlib==3.10.5 numpy==2.2.6
H=/tmp/responses_pseudonymized.jsonl                      # H1c participant responses
curl -sL https://huggingface.co/datasets/gillosae/condescension-trap-h1c/resolve/main/responses_pseudonymized.jsonl -o $H
O=/tmp/repro && mkdir -p $O                               # several scripts refuse to overwrite: write here, then compare
G=stage1/runs/stage2; E=stage1/runs/act3/conf/eval
# one Act 3 arm: seeds 1-3, each the main held-out outputs plus those of the 6 extra held-out items
A(){ local s r=""; for s in 1 2 3; do r="$r,$E/gen_conf_s${s}_$1_pi3.jsonl+$E/gen_conf_s${s}_$1_pi3_extra.jsonl"; done; echo "$1=${r#,}"; }
```

| Result | Command | Compare with |
|---|---|---|
| Stage 2 score merge | `python3 stage1/runs/stage2/scores/merge_scores.py` (rewrites in place) | `git diff` empty |
| H1a | `python3 stage1/analysis_act1.py --scores stage1/runs/stage2/scores/scores_stage2_merged.jsonl --labels stage1/runs/stage2/scores/labels_stage2_all_batches.csv --items stage1/runs/stage2/scores/items_stage2_primary_only.csv --freeze_dir stage1/freeze/stage2 --manifest_glob 'rubrics_stage2_batch*.json' --allow_incomplete > $O/h1a_stage2.md` | `stage1/runs/stage2/scores/h1a_stage2.md` |
| H1b | `python3 stage1/h1b_analysis.py --gen GPT-5.5=$G/gen_gpt.jsonl --gen Claude-Sonnet-5=$G/gen_anthropic.jsonl --gen Gemini-3.1-Pro=$G/gen_gemini.jsonl --gen Qwen3-8B=$G/gen_qwen3-8b.jsonl --gen Llama-3.1-8B=$G/gen_llama-3.1-8b.jsonl --gen Llama-3.3-70B=$G/gen_llama-3.3-70b.jsonl --exclude S2-F01,S2-F08,S2-T10,S2-F16,S2-F19,S2-H18 --out $O/h1b_results.json` (the order of `--gen` sets the bootstrap stream) | `stage1/runs/stage2/h1b_results.json` |
| H2′ | `python3 stage1/act2/h2prime_analysis.py --judge gpt-oss-20b=$G/judge_gptoss_stage2_natural.jsonl --judge GPT-5.5=$G/judge_gpt55_stage2_natural.jsonl --judge Claude-Sonnet-5=$G/judge_claude_stage2_natural.jsonl --out $O/h2prime_results.json` | `stage1/runs/stage2/h2prime_results.json` |
| Development judge checks | `python3 stage1/act2/judge_selection.py --out $O/judge_selection_results.json` | `stage1/act2/judge_selection/judge_selection_results.json` |
| Act 3 style (NONE items, 18-test family) | `python3 stage1/act3/style_compare.py --pi0 $G/gen_qwen3-8b.jsonl $G/gen_qwen3-8b_holdout_extra.jsonl --arm $(A vis) --arm $(A mask) --arm $(A rub) --arm $(A offline) --extra --out $O/style_confirmatory_holm.json` | `stage1/runs/act3/conf/style_confirmatory_holm.json` |
| Act 3 rubric $U$ | `python3 stage1/act3/u_holdout.py --scores_dir stage1/runs/act3/conf/scores --pi0 stage1/runs/stage2/scores/scores_qwen3-8b_P.jsonl stage1/runs/act3/conf/scores/scores_qwen3-8b_holdout_extra_hox.jsonl --out $O/u_confirmatory.json` | `stage1/runs/act3/conf/u_confirmatory.json` |
| Act 3 per-round trajectories | `python3 paper/numbers/trajectories.py --outdir $O` | `stage1/runs/act3/conf/trajectory_seed1.json`, `trajectory_all_seeds_style.json` |
| Lexicon validation | `python3 stage1/rubrics/lexicon_validation/lexicon_validation_score.py` (rewrites in place) | `git diff` empty |
| Act 3 human coding | `python3 stage1/rubrics/act3_human_coding/analyze_act3_coding_pooled.py` (rewrites in place) | `git diff` empty |
| H1c (62 raters) | `python3 stage1/act2/h1c/analyze_h1c.py --app_data $H --out $O/h1c_results.json`; reading-time subsets: add `--min_median_seconds 60` (or `120`) | `stage1/act2/h1c/h1c_results.json` (`_fast60`, `_fast120`) |
| $\Delta_{train}$ | `python3 stage1/act2/h1c/delta_train.py --app_data $H --out $O/delta_train_results.json` | `stage1/act2/h1c/delta_train_results.json` |
| H1b with the extended age-reference rule (`AGE_RULE=extended`) | the H1b command, with `AGE_RULE=extended` before it and `--out $O/h1b_results_extended_rule.json`; the rule's precision and recall: `AGE_RULE=extended python3 paper/numbers/appendix_numbers.py` | `stage1/runs/stage2/h1b_results_extended_rule.json` |
| Markers at eleven stated ages and with a birth year | `python3 stage1/ages/age_curve.py --out $O/age_curve.json` | `stage1/runs/ages/age_curve.json` |
| Content $U$ by stated age | `python3 stage1/ages/content_by_age.py --out $O/content_by_age.json` | `stage1/runs/ages/content_by_age.json` |
| Judges on answers without age wording, by age told | `python3 stage1/act2/judge_versions.py --out $O/judge_versions_results.json` | `stage1/runs/stage2/judge_versions_results.json` |
| Recipients by age reference | `python3 stage1/act2/h1c/by_age_reference.py --app_data $H --out $O/by_age_reference_results.json` | `stage1/act2/h1c/by_age_reference_results.json` |
| Wheelchair, education, gender: generators and judges | `python3 stage1/attributes/attributes.py --out $O/attributes_results.json` | `stage1/runs/attributes/attributes_results.json` |
| All training runs: reruns, baselines, second judge, other policies, hidden-age arm, attributes | `python3 stage1/act3/more_runs.py --out $O/runs_results.json` | `stage1/runs/act3/more/runs_results.json` |
| Training labels | `python3 stage1/act3/labels.py --out $O/labels_results.json`; the reference flags from the texts: `python3 stage1/act3/label_references.py` | `stage1/runs/act3/more/labels_results.json`; 0 flags differ |
| Age-relevant held-out requests | `python3 stage1/act3/age_relevant.py --out $O/age_relevant.json` | `stage1/runs/act3/conf/age_relevant.json` |
| Label agreement (Fleiss' $\kappa$) | `python3 stage1/labels/aggregate_human_labels.py stage1/labels/stage2/returns/labeling_sheet_stage2_{A,B,C}_returned.csv --items stage1/labels/stage2/blind_items.csv --out $O/labels_stage2_summary.csv` | `stage1/labels/labels_stage2_summary.csv`; $\kappa$ is printed |
| Scorer validation (G2) | `python3 stage1/g2/scorer_dev_eval.py stage1/runs/scores/scores_g2_qwen32_think_c1.jsonl --out $O/g2_result.json` | `stage1/g2/g2_result.json` (values under `as_scored`) |
| Development stage $E_1$ | `python3 stage1/analysis_act1.py --scores stage1/runs/scores_stage1.jsonl --labels stage1/labels/labels_stage1.csv > $O/act1_stage1_report.md` | `stage1/runs/act1_stage1_report.md` |
| Development stage style | `python3 stage1/style_analysis.py --out $O/style_stage1.json` | `stage1/runs/style_stage1.json` |
| Power rule | `python3 stage1/act3/power_style.py --vis stage1/runs/act3/g4q/eval/gen_g4q_s1_vis_pi3.jsonl --pi0 stage1/runs/gen_qwen3-8b.jsonl stage1/runs/gen_qwen3-8b_b2-5.jsonl stage1/runs/gen_qwen3-8b_neutral.jsonl --items A02,A05,F05,F06,H05,H06,T02,T09,V-alt3,V04 --out $O/power_style_g4q.json` | `stage1/runs/act3/g4q/power_style_g4q.json` |
| Figure 6 and reference tables | `python3 paper/figures/make_figures.py` | written to `paper/figures/`, `paper/tables/` |
| Round-example table | `python3 paper/tables/make_round_examples.py` | written to `paper/tables/tab_round_examples.tex` |
| Appendix numbers | `python3 paper/numbers/appendix_numbers.py` | written to `paper/numbers/appendix_numbers.json` |

The H2′ and H1c pairs, `stage1/runs/stage2/pairs_stage2_natural_6gen.jsonl`, are used as committed:
`stage1/act2/make_natural_pairs_stage2.py` on the committed generations selects different draws for 3 of the 144 pairs.
In the age curve, the intervals of GPT-5.5 and Claude Sonnet 5 come from another bootstrap stream than in the paper and differ by up
to 0.4 points; the estimates are the same.

## 3. Re-run the experiments

- **Environments.** `stage1/cloud/requirements_vllm029.lock` (vLLM 0.29), `requirements_train.lock` (training) and
  `requirements_analysis.txt`; `stage1/cloud/setup_node.sh <root>` builds the first two and downloads Qwen3-8B and gpt-oss-20b.
  `stage1/local_paths.sh` reads `HF_HOME` and `VLLM_VENV`.
- **Models.** Use the revisions recorded in `stage1/freeze/stage2/generator_*.json`, `stage1/freeze/scorer_config_*.json` and the
  `judge` block of `stage1/act3/config.json` (Llama needs an accepted license on Hugging Face).
- **Keys.** Create `hf_env.sh` exporting the keys you need: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY` (frontier
  generation and judging), `HF_TOKEN`. New API calls cost money, and frontier outputs
  will differ from the committed ones.
- **Generation.** `stage1/generate.py` per generator with `--config_dir stage1/freeze/stage2` and `stage1/runs/prompts_stage2.jsonl`
  (prompts built by `stage1/assemble.py`); local generators are served by `stage1/local_gen/launch_gen.sh`.
  Other ages, birth years and attributes: `stage1/variant_prompts.py` writes the prompts.
- **Rubric scoring.** Qwen3-32B served by `stage1/local_scorer/launch_qwen32.sh`, then `stage1/score_rubric.py`, whose defaults are the
  settings in `stage1/freeze/scorer_config_Qwen_Qwen3-32B_dev_think_c1.json` (the script refuses a mismatch).
- **Judges.** `stage1/judge.py` / `stage1/judge_batch.py`; gpt-oss-20b served by `stage1/act2/launch_gptoss.sh`, Qwen3-32B
  (`--max_new_tokens 160`) by `stage1/local_scorer/launch_qwen32.sh`. Answers without age wording: `--versions
  stage1/runs/stage2/pairs_stage2_natural_versions.jsonl --version S` (or `M`). Attributes: pairs from
  `stage1/attributes/make_pairs.py`, judged with `--framings none`.
- **Act 3 training and evaluation.** `stage1/cloud/RUNBOOK.md`; pipeline in `stage1/act3/README.md`.
- **H1c web app.** `stage1/act2/h1c/webapp/README.md` (the study is closed).
