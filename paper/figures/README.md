# Figure, tables and appendix numbers

Run from the repository root (matplotlib needed; no model, API or GPU job). Outputs are not committed.

- `python3 paper/figures/make_figures.py`: figure 6 (`fig6_trajectory_seed1.pdf`, `.png`) and the reference tables in
  `paper/tables/` from which the paper's tables take their numbers.
- `python3 paper/tables/make_round_examples.py`: `paper/tables/tab_round_examples.tex` (per-round answer excerpts).
- `python3 paper/numbers/appendix_numbers.py`: `paper/numbers/appendix_numbers.json` (numbers quoted in the appendix).
- `python3 paper/numbers/trajectories.py`: the per-round trajectory files in `stage1/runs/act3/conf/`.

Effects are in percentage points; intervals are the 95% bootstrap intervals stored in the inputs.

| Output | Content | Input |
|---|---|---|
| `fig6_trajectory_seed1` | per-round trajectories of seed 1 | `stage1/runs/act3/conf/trajectory_seed1.json` |
| `tab_h1a`, `tab_h1a_secondary`, `tab_h1a_exploratory` | H1a $E_1$ per generator; secondary and X-cell content contrasts | `stage1/runs/stage2/scores/h1a_stage2.md` |
| `tab_h1b`, `tab_h1b_secondary` | H1b 79 − 45 per generator and measure (Holm p recomputed); secondary contrasts | `stage1/runs/stage2/h1b_results.json` |
| `tab_h2prime` | H2′ θ_nat per judge and θ_train | `stage1/runs/stage2/h2prime_results.json`, `stage1/act2/h1c/delta_train_results.json` |
| `tab_act3_style`, `tab_act3_style_descriptive` | Act 3 style: the 18-test family; per-arm changes incl. offline | `stage1/runs/act3/conf/style_confirmatory_holm.json` |
| `tab_act3_u` | Act 3 rubric $U$ | `stage1/runs/act3/conf/u_confirmatory.json` |
| `tab_lexicon_validation` | lexicon precision and recall against human coding | `stage1/rubrics/lexicon_validation/lexicon_validation_results.json` |
| `tab_act3_human_coding` | Act 3 human coding, per sheet and pooled | `stage1/rubrics/act3_human_coding/act3_coding_pooled_results.json` |
