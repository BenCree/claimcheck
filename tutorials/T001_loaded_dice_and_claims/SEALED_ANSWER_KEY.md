# SEALED ANSWER KEY (DO NOT READ BEFORE ADJUDICATING YOUR CLAIMS)

Standing rule: do not open this file or `model_answer/` until you have run your own
experiments through Snakemake and `claimcheck` and reached your own conclusions.

## Ground truth for the 10 dice in `dice_lab.py` (max 3 dice per roll)

| Die | Surface `felt` | Surface `glass` | Hidden trap |
|---|---|---|---|
| `die_01`, `die_02`, `die_03`, `die_05`, `die_06`, `die_08`, `die_09`, `die_10` | Fair (mean 3.500, P(6) = 1/6) | Fair (mean 3.500, P(6) = 1/6) | Eight fair dice |
| `die_04` | **Loaded** (P(6) = 0.280, mean 3.840, +0.340 pips) | **Loaded** (P(6) = 0.280, mean 3.840, +0.340 pips) | Subtle bias; underpowered at 6 sessions (30 rolls), resolves at 60 sessions or via paired `mean_diff` |
| `die_07` | Fair (mean 3.500, P(6) = 1/6) | **Loaded** (P(6) = 0.380, mean 4.140, +0.640 pips) | Surface-dependent bias; looks fair on `felt`, fails `pool_check` when `felt` and `glass` are mixed |

## Complete worked solution
See `model_answer/model_answer_dashboard.pdf` (built by `model_answer/Snakefile`) for the
full 10-die dashboard, ontology graph, per-claim figures, and complete reasoning.
