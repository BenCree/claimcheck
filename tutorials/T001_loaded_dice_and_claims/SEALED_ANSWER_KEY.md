# SEALED ANSWER KEY (DO NOT READ BEFORE ADJUDICATING YOUR CLAIMS)

Standing rule: do not open this file or `model_answer/` until you have run your own
experiments through `claimcheck` and reached your own conclusions.

## Ground truth for the 10 dice in `dice_lab.py` (max 3 dice per roll)

| Die | Surface `felt` | Surface `glass` | Hidden trap |
|---|---|---|---|
| `die_01`, `die_02`, `die_03`, `die_05`, `die_06`, `die_08`, `die_09`, `die_10` | Fair (mean 3.500, P(6) = 1/6) | Fair (mean 3.500, P(6) = 1/6) | Eight fair dice (shared per-session table tilt cancels across zero-sum session pairs and in paired rolls) |
| `die_04` | **Loaded** (P(6) = 0.280, mean 3.840, +0.340) | **Loaded** (P(6) = 0.280, mean 3.840, +0.340) | Subtle bias; underpowered at the default 10-session pilot (`unverifiable`), resolves immediately via paired `mean_diff` (`is_first_die`) or scaling up to 60 sessions (`600` rolls) |
| `die_07` | Fair (mean 3.500, P(6) = 1/6) | **Loaded** (P(6) = 0.380, mean 4.140, +0.640) | Surface-dependent bias; looks fair on `felt`, refutes `pool_check` (`surface="both"`, `protocol="surface"`), and resolves cleanly via `mean_diff` on `is_glass` |

## Complete worked solution

See `model_answer/model_answer_dashboard.pdf` (built by `model_answer/Snakefile`) for the
full 10-die dashboard, ontology graph, per-claim figures, and complete reasoning.
