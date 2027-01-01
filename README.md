# claimcheck

[![CI](https://github.com/BenCree/claimcheck/actions/workflows/ci.yml/badge.svg)](https://github.com/BenCree/claimcheck/actions/workflows/ci.yml)

claimcheck checks what people claim about a dataset by computing it again.

You put a small text file, `context.toml`, next to your data. It says what each column is,
what unit it is in, and what somebody claims about it: "these two columns correlate at 0.9".
claimcheck reads the data, computes the number with a 95% confidence interval, and gives one
of three answers: the claim holds, the claim is refuted, or the data cannot tell.

A wrong number copied from a paper, by a person or by a language model, does not look wrong.
So claimcheck never takes a number as given: it computes it from the data.

This is what it says about the example in `examples/toy/`, which asks whether a cheap score
can replace a slow measurement (100 samples in ten batches). The output is shortened and wrapped:

```
REFUTED R1_proxy_predicts   claimed 0.9  ->  claimed 0.9 lies OUTSIDE
        the 95% CI [0.912, 0.959] for r = 0.936, resampling 10 batch(s)
HOLDS   R2_control_finds_nothing   claimed 0.0  ->  claimed 0.0 lies within
        the 95% CI [-0.004, 0.303] for r = 0.157, resampling 10 batch(s)
?       R3_proxy_error_has_no_sign   claimed 0.5  ->  claimed 0.5 lies within
        the 95% CI [0.375, 1] for sign_test = 0.75 ... but the interval is 0.625 wide ...
        The data cannot tell, which is not the same as the claim holding ...
```

- The first claim is refuted because the score is *better* than claimed. A verdict is about
  the claim. It does not say whether the result is good.
- The second is a control: random numbers should not correlate with the measurement. The data
  agree.
- The third says that the score is too high as often as too low. With so few batches the data
  cannot tell. That is an answer too, and never a pass.

## Install

You need Python 3.11 or newer (`python3 --version` shows yours), on Linux or macOS. On Windows, use
it inside [WSL](https://learn.microsoft.com/windows/wsl/install). In a virtual environment:

```bash
pip install git+https://github.com/BenCree/claimcheck
```

It is not on PyPI, where the name `claimcheck` belongs to another project. pip calls this one
`pyclaimcheck`. For a newer version, or if pip lists a `claimcheck` too, run
`pip uninstall claimcheck pyclaimcheck` and install again.

The core needs nothing but Python. Figures and some of the output formats need more packages,
which you ask for by name ([the list](docs/REFERENCE.md#installation)):

```bash
pip install "pyclaimcheck[figures,graph] @ git+https://github.com/BenCree/claimcheck"
```

## Five minutes with the example

```bash
git clone https://github.com/BenCree/claimcheck
cd claimcheck
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
cd examples/toy
python -m claimcheck.relate .       # checks the claims, writes results/claims.json
python -m claimcheck.dashboard .    # shows them on a page, results/dashboard.html
```

`relate` prints the lines above in full, with a note under each. On the page, look for "All Claims
Overview".

Now open `context.toml`, change `claimed = 0.9` to `claimed = 0.94`, and run `relate` again.
The first claim holds, and a warning tells everybody why:

```
WARNING changed_claim: R1_proxy_predicts
    on 2026-12-30 this claim was refuted with an estimate of 0.936426, and since then it has
    changed: claimed was 0.9 and is 0.94. ...
```

A claim that is written to fit its result cannot fail, so write the number down before you look.
`verdicts.jsonl` keeps what each claim said. Change it back, run `relate`, and the warning goes.

## The three verdicts

| printed | in the files | meaning |
|---|---|---|
| `HOLDS` | `agrees` | the claimed value is inside the interval |
| `REFUTED` | `refuted` | the claimed value is outside the interval |
| `?` | `unverifiable` | no answer: the interval is too wide, there are too few independent units, a column has no unit, ... The reason is always printed |

![Left: the data. Right: each claim against its interval](examples/toy/figures/verdicts.png)

On the right, the black line is the claim and the coloured bar is the measured interval. For
most methods that is a bootstrap: claimcheck draws your data again 2,000 times and looks how far
the number moves. Samples of one batch are not independent, so it can draw whole batches instead
of rows. You name that column in `resampling_unit`. [The exact rules](docs/REFERENCE.md#the-three-verdicts)

## Your own data

This is a complete `context.toml` with one claim, the first one of the example.

```toml
[project]
name = "my_project"

[[datasets]]
id = "runs"
origin = "computed"                # a script made the file; "manual" if a person did
files = ["data/measurements.csv"]

[[variables]]
dataset = "runs"
name = "cheap_score"
unit = "1"                         # "1" says: this number has no unit

[[variables]]
dataset = "runs"
name = "slow_measure_kJ"
unit = "kJ/mol"

[[relationships]]
id = "R1_proxy_predicts"           # its name in the output
x = "runs.cheap_score"
y = "runs.slow_measure_kJ"
kind = "correlation"
method = "pearson"
claimed = 0.9                      # the number somebody claims
resampling_unit = "batch"          # the column that says which rows belong together
```

`python -m claimcheck.validate .` finds mistakes in it, such as a misspelt column, and `relate`
checks the claim. In a script, add `--check` to `validate`: it then ends with exit status 1 if there
is an error. A `"manual"` file also needs `source`, `retrieved` and `sha256`, and is refused when it
has changed.

A claim can also compare two files, such as computed and measured values for the same ligands. Add
`join = "ligand"`, a column in which each file has each ligand once, so average repeats first
([an example](examples/energy_vs_affinity/context.toml)).

You can also start from a CSV file:

```bash
python -m claimcheck.scaffold my-project my-data.csv --no-multi-agent
```

This writes a `context.toml` with your columns in it. Units and claims stay empty, because the
data do not say what they are. (Without the last option it also writes files for AI agents.)

## What you can claim

| about | methods |
|---|---|
| two columns that go together | `pearson`, `spearman`, `kendall` |
| a score that finds the positives | [`roc_auc`](docs/roc_auc.md), [`bedroc`](docs/bedroc.md), [`topn_recovery`](docs/topn_recovery.md), `precision`, `recall`, `f1` |
| one score that is better than another | [`roc_auc_difference`](docs/roc_auc_difference.md), [`bedroc_difference`](docs/bedroc_difference.md), `pearson_difference`, `spearman_difference`, `mae_difference` |
| one column | `mean`, `median`, `sd`, `fraction`, `sign_test`, [`binomial_count`](docs/binomial_count.md) |
| two groups, or a part and its total | `mean_diff`, `var_share` |
| replicates | [`pooled_sd`, `pooled_se`, `pool_check`](docs/pooled_sd.md) |
| a free energy over two states | `stratified_dF` |

Instead of one value you can claim a range, `claimed_range = [0.8, 1.0]`. It holds only when the
whole interval is inside it. [Every method and key](docs/REFERENCE.md#relationships)

## What it does not do

- It does not run your analysis. It reads the data you already have, as CSV files.
- It does not guess a unit or a claim, and it does not read claims out of a PDF. It asks for a unit,
  but it does not check that the unit is right.
- If you name no `resampling_unit`, it takes every row as independent, and says so. When they
  are not, the interval is too narrow.
- With few units the interval is too narrow: a true mean is refuted 16% of the time at 5 units and
  7% at 20, where 5% is meant.
- It warns when a claim with an `id` is edited after its result. It cannot know what you saw before that.
- It does not sign its results, so a verdict file does not prove who made it.

## Where the rest is

- [The example](examples/toy/README.md), explained.
- [Tutorial](docs/TUTORIAL.md): the other commands and the Python functions, in one sitting.
- [Reference](docs/REFERENCE.md): every module and key, a larger example with Snakemake, and how to
  publish data and verdicts (Croissant, DCAT, RO-Crate, RDF).
- [Interactive tutorials](tutorials/README.md): loaded dice, public drug discovery data, and a made-up enzyme.
- [Basic checks for simulations](docs/bestpractices.md): repeats, overlap, drift, box and settings, each with the
  paper behind it. When claimcheck judges your claims, it also warns about the ones that fail.
- [Using it from an AI assistant](docs/propose_and_mcp.md) through MCP.
- [Contributing](CONTRIBUTING.md): set up, run the tests, add a method.

## Citing and licence

Cite the software ([CITATION.cff](CITATION.cff)) with the version, or with the commit that
`pip freeze` shows.
MIT licence, see [LICENSE](LICENSE). The rules of [PSDI](docs/REFERENCE.md#psdi) that come
with it are [CC0](claimcheck/resources/psdi/LICENSE).
