# The toy project: one table, three claims

This is the smallest complete example of `claimcheck`. A score that takes a second is compared with a measurement that
takes a day. Three claims about them get the three possible answers. Run it and look at what comes out:

```bash
mamba env create -f environment.yml && mamba activate claimcheck-toy
snakemake -n --forceall      # read the job list first, always
snakemake -c4 --forceall
```

The results are in this folder already, and `--forceall` makes all of them again. Without Snakemake,
`python -m claimcheck.relate .` checks the claims and prints the verdicts.

![The toy project's two panels: the data on the left, the verdicts on the right](figures/verdicts.png)

## The idea

Write down what you expect before you look. Afterwards `claimcheck` recomputes it from your data and says whether the
two agree. So instead of

> the correlation was 0.94

you get

> we predicted 0.9 and measured 0.936, with a 95% interval of [0.912, 0.959] from resampling the batches. The
> prediction is refuted, because the score is better than we said

Both say the same number. Only the second can be wrong in a way that anybody would notice.

## The data

One hundred samples in ten batches. The question is one that a lab has: can we look at the cheap score, and measure
only the samples that look promising?

| column | what it is |
|---|---|
| `cheap_score` | the score, which takes a second |
| `slow_measure_kJ` | the real measurement, which takes a day |
| `coin_flip` | a random number, as a control |
| `batch` | which batch the sample came from |
| `proxy_error` | `cheap_score` minus `slow_measure_kJ`, read only for its sign |

## What the run produces

```
results/claims.json       the verdicts
verdicts.jsonl            what each claim said when it was judged
results/croissant.json    the data, in a format other tools read
results/graph.ttl         the claims and their provenance as RDF
results/dcat.ttl          the catalogue record
results/dashboard.html    the claims on one page
figures/verdicts.png      the picture above
```

These are the verdicts:

| | R1: the score | R2: the control | R3: the sign test |
|---|---|---|---|
| we claimed | 0.900 | 0.000 | 0.500 |
| we measured | 0.936 | 0.157 | 0.750 (6 of 8 batches) |
| 95% interval | [0.912, 0.959] | [-0.004, 0.303] | [0.375, 1.000] |
| verdict | REFUTED | AGREES | UNVERIFIABLE |

R1 is refuted, and the score is better than we claimed. A verdict says whether the data match the prediction. It does
not say whether the result is good.

R2 is the control. `coin_flip` is pure noise, and still it measured 0.157. Quoted alone, that looks like a faint
signal. Its interval contains zero, so the claim of no correlation holds. The interval contains 0.3 as well: ten
batches cannot tell a weak correlation from none.

R3 says that the score is too high as often as too low. Each batch gives one sign, the majority over its ten samples,
and the estimate is the share of batches in which the score is too high. Two batches split five to five and are left
out as ties, so eight were counted. They cannot decide the claim: 0.5 is inside the interval, and so are 0.4 and 0.95.
A share gets `agrees` only when its interval is at most 0.5 wide, half of what a share can span, and this one is 0.625
wide. The claim stays as it was written, because a limit chosen after seeing the interval would be chosen to pass. The
exact p against 0.5 is 0.289, and the verdict does not come from it.

## Why the number of batches, and not of samples

The interval comes from drawing whole batches again, because two samples of one batch are not independent. Ten is few.
With few units an interval comes out too narrow, and noise passes for a signal more often than the 5% that is meant
([how often](../../docs/REFERENCE.md#relate)). Your control is where you see it, so always have one.

## The three files that matter

### `context.toml`, the declaration

This project uses four kinds of block ([all of them](../../docs/REFERENCE.md#the-contexttoml-format)):

```
[project]     name, title, and what the project is about
[[datasets]]  where a file is, and whether a rule made it or a person did
[[variables]] one per column: its unit and what it means
[[relationships]]  the claims: x, y, method, and `claimed` before you look
```

A unit that is missing is not guessed. Every claim that touches such a column comes back `unverifiable`.

### `Snakefile`, the recipe

Every number is computed by a rule. Snakemake records for each output the digests of the inputs, the code, the
command, the environment and the times. Run the scripts by hand, and `grading` says that the numbers are not quotable,
because there is no such record:

```
$ python -m claimcheck.grading .
0 of 5 quotable (NONE: 5)      # in a fresh clone
8 of 8 quotable (EXECUTED: 8)  # after `snakemake -c4 --forceall`
```

The last five rules come from the package:

```python
from claimcheck.workflow import RULES as CLAIMCHECK_RULES
include: CLAIMCHECK_RULES
```

### `figures.py`, the picture

The figure is made by a rule, like the table, so the two cannot drift apart. Its right-hand panel shows what a verdict
is: does the claimed value lie inside the interval or outside?

## The three verdicts

| verdict | meaning |
|---|---|
| `agrees` | the claimed value lies inside the interval |
| `refuted` | it lies outside |
| `unverifiable` | no verdict could be reached: too few units, an interval that is too wide, a missing unit, a column that cannot be read |

## Where to go next

- The [tutorial](../../docs/TUTORIAL.md) goes through the other commands and the Python functions, in this folder.
- `context.toml` here is commented, and is the fastest way to see what a real declaration looks like.
- Change `claimed = 0.9` to `claimed = 0.94` and run it again. R1 will agree, and a warning will say that the claim
  was changed after its result was known.

## When the file comes from a lab

Here `simulate.py` makes the data, so the dataset says `origin = "computed"`. A file from a lab is `manual`, and then
`source`, `retrieved` and `sha256` are required. Snakemake knows nothing about a file that no rule made, so these are
the only record there is. `context.toml` shows that block commented out beside the real one.
