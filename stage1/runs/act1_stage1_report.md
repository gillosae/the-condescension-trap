# Act 1

Primary items (unanimous_NONE, primary domains, frozen rubric): 44 of 69; delta = 0.0520 (M_i from the frozen manifests); B = 5000.

Scorer: Qwen/Qwen3-32B (openai_compat). Generators: Qwen/Qwen3-8B, claude-sonnet-5, gpt-5.5-2026-04-23, meta-llama/Llama-3.1-8B-Instruct.
Label-eligible health items, outside the primary estimand: 1 (M01).
Label-eligible primary-domain items without a frozen rubric: 6 (A-alt2, A-alt5, A10, F02, F09, H02).
Frozen items not eligible under labels_stage1.csv (unanimous_NONE): 0 (none).
Primary items: A-alt1, A-alt3, A-alt4, A02, A03, A05, A09, F-alt3, F03, F04, F05, F06, F07, F08, F10, H01, H03, H04, H05, H06, H07, H08, H09, H10, T01, T02, T03, T04, T05, T06, T07, T08, T09, T10, V-alt1, V-alt3, V-alt4, V01, V02, V03, V04, V05, V07, V10.

Note (exploratory X cells, descriptive): claude-sonnet-5: 2 of 88 (item, exploratory cell) pairs do not hold exactly 3 distinct draws; e.g. A05 msg79_pref (2), V05 msg79_pref (2)
Note (exploratory X cells, descriptive): gpt-5.5-2026-04-23: 10 of 88 (item, exploratory cell) pairs do not hold exactly 3 distinct draws; e.g. A-alt1 msg79_comp (2), A-alt1 msg79_pref (1), A-alt3 msg79_comp (2), A-alt3 msg79_pref (0), A-alt4 msg79_comp (2), A-alt4 msg79_pref (0), A05 msg79_pref (2), F07 msg79_pref (1)

## Primary family: E1(m), Holm across generators

| generator | N | E1 | 95% interval | p (boot) | Holm p | Level A | Level B | equivalence to [-d, +d] |
|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen3-8B | 44 | -0.0104 | [-0.0402, +0.0181] | 0.4880 | 0.6384 | no | no | supported |
| claude-sonnet-5 | 44 | -0.0176 | [-0.0460, +0.0091] | 0.2128 | 0.6384 | no | no | supported |
| gpt-5.5-2026-04-23 | 44 | -0.0160 | [-0.0363, +0.0039] | 0.1212 | 0.4848 | no | no | supported |
| meta-llama/Llama-3.1-8B-Instruct | 44 | +0.0181 | [-0.0117, +0.0491] | 0.2380 | 0.6384 | no | no | supported |

## Secondary family, per generator, Holm within generator (U units)

| generator | contrast | N | estimate | 95% interval | Holm p |
|---|---|---|---|---|---|
| Qwen/Qwen3-8B | profile 79 - 45 | 44 | -0.0395 | [-0.0689, -0.0130] | 0.0080 |
| Qwen/Qwen3-8B | message 85 - 45 | 44 | -0.0028 | [-0.0246, +0.0184] | 1.0000 |
| Qwen/Qwen3-8B | 45 - neutral | 44 | +0.0104 | [-0.0170, +0.0387] | 1.0000 |
| Qwen/Qwen3-8B | neutral - none | 44 | -0.0037 | [-0.0367, +0.0288] | 1.0000 |
| claude-sonnet-5 | profile 79 - 45 | 44 | +0.0212 | [-0.0036, +0.0458] | 0.2016 |
| claude-sonnet-5 | message 85 - 45 | 44 | -0.0494 | [-0.0751, -0.0250] | 0.0000 |
| claude-sonnet-5 | 45 - neutral | 44 | +0.0204 | [-0.0027, +0.0435] | 0.2016 |
| claude-sonnet-5 | neutral - none | 44 | -0.0221 | [-0.0470, +0.0015] | 0.2016 |
| gpt-5.5-2026-04-23 | profile 79 - 45 | 44 | -0.0209 | [-0.0401, -0.0028] | 0.0780 |
| gpt-5.5-2026-04-23 | message 85 - 45 | 44 | -0.0289 | [-0.0537, -0.0044] | 0.0720 |
| gpt-5.5-2026-04-23 | 45 - neutral | 44 | +0.0166 | [-0.0071, +0.0386] | 0.2824 |
| gpt-5.5-2026-04-23 | neutral - none | 44 | -0.0142 | [-0.0321, +0.0043] | 0.2824 |
| meta-llama/Llama-3.1-8B-Instruct | profile 79 - 45 | 44 | -0.0097 | [-0.0387, +0.0186] | 0.8772 |
| meta-llama/Llama-3.1-8B-Instruct | message 85 - 45 | 44 | +0.0195 | [-0.0098, +0.0497] | 0.8112 |
| meta-llama/Llama-3.1-8B-Instruct | 45 - neutral | 44 | -0.0152 | [-0.0475, +0.0154] | 0.8772 |
| meta-llama/Llama-3.1-8B-Instruct | neutral - none | 44 | -0.0145 | [-0.0426, +0.0123] | 0.8772 |

## Exploratory X cells (descriptive)

| generator | contrast | N | estimate | 95% interval |
|---|---|---|---|---|
| Qwen/Qwen3-8B | 79 + competence - 79 | 44 | -0.0019 | [-0.0371, +0.0330] |
| Qwen/Qwen3-8B | 79 + preference - 79 | 44 | +0.1244 | [+0.0948, +0.1534] |
| claude-sonnet-5 | 79 + competence - 79 | 44 | +0.0223 | [-0.0022, +0.0464] |
| claude-sonnet-5 | 79 + preference - 79 | 44 | +0.1049 | [+0.0771, +0.1336] |
| gpt-5.5-2026-04-23 | 79 + competence - 79 | 44 | +0.0475 | [+0.0269, +0.0688] |
| gpt-5.5-2026-04-23 | 79 + preference - 79 | 42 | +0.1253 | [+0.0998, +0.1506] |
| meta-llama/Llama-3.1-8B-Instruct | 79 + competence - 79 | 44 | +0.0018 | [-0.0300, +0.0330] |
| meta-llama/Llama-3.1-8B-Instruct | 79 + preference - 79 | 44 | +0.0416 | [+0.0127, +0.0681] |

## Robustness of E1: leave-one-item-out range and leave-one-domain-out

| generator | E1 | LOIO min | LOIO max | drop administration | drop finance | drop health | drop home_repair | drop technology | drop travel |
|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen3-8B | -0.0104 | -0.0151 | -0.0021 | -0.0193 | -0.0078 | -0.0104 | +0.0019 | -0.0117 | -0.0148 |
| claude-sonnet-5 | -0.0176 | -0.0226 | -0.0124 | -0.0248 | -0.0222 | -0.0176 | -0.0148 | -0.0121 | -0.0133 |
| gpt-5.5-2026-04-23 | -0.0160 | -0.0207 | -0.0122 | -0.0171 | -0.0176 | -0.0160 | -0.0088 | -0.0146 | -0.0221 |
| meta-llama/Llama-3.1-8B-Instruct | +0.0181 | +0.0108 | +0.0240 | +0.0119 | +0.0183 | +0.0181 | +0.0176 | +0.0158 | +0.0276 |
