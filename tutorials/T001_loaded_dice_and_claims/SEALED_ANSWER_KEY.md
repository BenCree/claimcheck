# Answer key of tutorial 1: read it last

Do not read on, or open `model_answer/`, before you have rolled the dice and judged your own claims.

## The ten dice

| Die | On `felt` | On `glass` | What makes it hard |
|---|---|---|---|
| `die_01`, `die_02`, `die_03`, `die_05`, `die_06`, `die_08`, `die_09`, `die_10` | Fair (mean 3.500, P(6) = 1/6) | Fair (mean 3.500, P(6) = 1/6) | The tabletop tilts a little in each session, and that favours some faces. It cancels over each pair of sessions, and between dice that are rolled together |
| `die_04` | Loaded (P(6) = 0.280, mean 3.840, +0.340) | Loaded (P(6) = 0.280, mean 3.840, +0.340) | The bias is small. Ten sessions often miss it, also beside a fair die (`mean_diff` on `is_first_die`): the claim that the die is fair still agrees, or a range that says it is loaded comes back `unverifiable`. 60 sessions (600 rolls) show it |
| `die_07` | Fair (mean 3.500, P(6) = 1/6) | Loaded (P(6) = 0.380, mean 4.140, +0.640) | It looks fair on `felt`. `mean_diff` on `is_glass` (`surface="both"`) shows the difference and measures it. `pool_check` with `protocol="surface"` is refuted too, but so it is for every die |

## A worked solution

`model_answer/model_answer_dashboard.pdf` shows a whole investigation: 24 claims with their figures and verdicts, the
graph, and the reasoning. `model_answer/Snakefile` makes it. Only `die_07` is rolled on `glass` there, so it says
nothing about the other nine dice on that surface.
