# claimcheck reference

The modules, the keys of `context.toml`, and the vocabulary. New here? Start with the [README](../README.md), then
the [tutorial](TUTORIAL.md).

Contents: [The example project](#the-example-project) · [Three verdicts](#the-three-verdicts) ·
[Module reference](#module-reference) · [The vocabulary](#the-closed-vocabulary) ·
[`context.toml`](#the-contexttoml-format) · [Installation](#installation)

---

## The example project

```bash
pip install -e ".[dev]"

cd examples/energy_vs_affinity
snakemake -n          # always look at the job list first
snakemake -c1         # takes a few seconds
```

`examples/energy_vs_affinity/` is a small project with two tables: an interaction energy for each of 200 complexes,
and a binding affinity for each. `complex_name` joins them. The numbers are made up: `make_data.py` drew both tables,
so that there is something to find. The second one stands in for a table that somebody typed in by hand.

What the rules print, shortened and wrapped:

```
  HOLDS   energies.e_int_kcal ~ affinity.experimental_pKD   claimed -0.5  ->  claimed -0.5 lies
          within the 95% CI [-0.559, -0.327] for r = -0.450, resampling 160 compound_group(s)
  REFUTED energies.e_int_kcal ~ energies.n_lig_atoms   claimed 0.0  ->  claimed 0.0 lies
          OUTSIDE the 95% CI [-0.678, -0.502] for r = -0.597, resampling 160 compound_group(s)
  {'agrees': 1, 'refuted': 1} over 400 row(s) -> results/claims.json
  results/croissant.json  —  2 record set(s), 3 field(s), 2 claim(s), 1 refuted, 0 unverifiable
  results/dcat.ttl  —  39 lines of dcat
  results/graph.ttl  —  155 triples, 10 node kind(s): Artefact, Claim, Dataset, Evidence,
                          Field, FileObject, Method, Node, Ontology, Relationship
  affinity (rests on measured_affinity): nothing in doubt
  energies (rests on energy): 2 caveat(s)
  OPEN  [assumed] docked_pose --approximates--> crystal_pose
  OPEN  [assumed] older_docking_score --approximates--> interaction_strength
  6 claim(s) over 6 node(s), 2 delivery(ies), 2 open question(s) -> results/belief.json
```

The claim that the energy goes with the affinity holds. The control says that the energy does not go with the size of
the ligand, and it is refuted: that correlation is -0.597, stronger than the -0.450 with the affinity. So ranking by
this energy favours big molecules more than good ones. Neither number means much without the other, which is why both
are in the file.

You do not need Snakemake. Every step is a plain command:

```bash
python -m claimcheck.relate .        # writes results/claims.json
python -m claimcheck.croissant .     # writes results/croissant.json
python -m claimcheck.belief .        # writes results/belief.json
```

Snakemake is worth having because it records, for every output file, the sha256 of each input, the code, the command,
the software environment and the times. claimcheck reads that record and never writes a second one.

---

## The three verdicts

`relate` compares the claimed value with a 95% confidence interval that it computes from your data. For most methods
that is a bootstrap: the data are drawn again 2,000 times, with replacement, and the interval holds the middle 95% of
the results.

| verdict | printed | means | belief status |
|---|---|---|---|
| `agrees` | `HOLDS` | the claim is inside the interval, and the interval is no wider than the claim's width limit | `measured` |
| `refuted` | `REFUTED` | the claim is outside the interval | `falsified` |
| `unverifiable` | `?` | no verdict was reached | `untested` |

`unverifiable` is never a pass. The reason is always printed. You get it when

- the interval is too wide to tell,
- there are fewer than three independent units to resample, or fewer than five in either class of `mean_diff`,
  `roc_auc`, `bedroc` and their differences, or in the denominator of `recall`, `precision` and `f1`,
- a row that the claim would use has no label in its unit column,
- a column has no declared unit,
- two datasets need a join key and none is given,
- the method is not one that claimcheck has.

```
  ?       t.a ~ t.b   claimed 0.5  ->  fewer than 3 independent units to resample over g,
                                       so no interval exists
```

A point claim agrees only when the interval is not too wide. The limit is `max_ci_width` on the claim, or else half of
what the statistic can span: 1.0 for a correlation or a difference of two AUCs or BEDROCs, 2.0 for a difference of two
correlations, 0.5 for a ROC AUC, a BEDROC or a share (`fraction`, `sign_test`, `binomial_count`, `topn_recovery`,
`recall`, `precision`, `f1`). Without a limit, 2 of 4 would agree with a claimed 0.02 as well as with 0.98, because
its interval is [0, 1]. A share near one half needs about 16 units to come under 0.5.

A value in your own unit (`mean`, `sd`, ...) has no limit, because no width is too wide by itself, and a point claim
that agrees that way gets the advice `no_width_limit`. So state `max_ci_width`, or a `claimed_range = [lo, hi]`, which
agrees only when the whole interval lies inside it. Do that before you look at the interval.

A claim that you edit after you saw its result still gets a verdict, and with it the warning `changed_claim`, which
prints the old value. `verdicts.jsonl`, beside `context.toml`, holds what each judged claim said and what came of it:
commit both. Leave the claim as it is and register a better one under a new `id`.

Why an interval, and not a tolerance around the estimate that somebody picks: on five rows, such a tolerance refutes a
true claim as readily as a false one.

---

## Module reference

| module | for | needs |
|---|---|---|
| [`relate`](#relate) | recompute a claimed relationship | *nothing* |
| [`figures`](#figures) | one figure per claim, with its caption in a file beside it | `matplotlib` |
| [`datasets`](#datasets) | load data; refuse a changed hand-copied file or a join that multiplies rows | *nothing* |
| [`units`](#units) | convert between declared units, or raise | *nothing* |
| [`labels`](#labels) | a positive rate that carries the rule defining it | *nothing* |
| [`belief`](#belief) | what rests on what, and what a refutation puts in doubt | *nothing* |
| [`vocabulary`](#vocabulary) | the 7 statuses, 13 predicates, 7 node kinds | *nothing* |
| [`jobs`](#jobs) | why a run was launched and what would have counted as success | `rdflib` to publish |
| [`grading`](#grading) | grade each file against Snakemake's own run record | *nothing* |
| [`conform`](#conform) | go through published metadata: does it validate, and can it be read? | the validators it calls |
| [`scaffold`](#scaffold) | write a working project around one or more CSVs | *nothing* |
| [`emit`](#emit) | the list of output formats, and their command | *nothing* |
| [`namespace`](#namespace) | one definition of the project's identifier base | *nothing* |
| [`croissant`](#croissant) | how to *read* the dataset | *nothing* |
| [`graph`](#graph) | columns, claims and digests as RDF | `rdflib` |
| [`dcat`](#dcat) | how to *find* the dataset | `rdflib` |
| [`evi`](#evi) | the two propagation rules a reasoner needs | `rdflib` |
| [`psdi`](#psdi) | DCAT in PSDI's profile, checked against PSDI's own rules | `pyshacl` |
| [`rocrate`](#rocrate) | the whole directory, named and hashed | `rocrate`, `roc-validator` |
| [`dashboard`](#dashboard) | one HTML page per project, or an index of many, as files or served | *nothing* |
| [`propose`](propose_and_mcp.md) | the open questions of a project and the experiments proposed for them, in `results/proposals.json` | *nothing* |
| [`mcp_server`](propose_and_mcp.md) | lets a language model read the verdicts and register claims (Model Context Protocol) | *nothing* |
| [`validate`](#relate) | find mistakes in `context.toml`, such as a misspelt column, before anything is computed. With `--check` an error ends in exit status 1 | *nothing* |
| [`scrutiny`](#relate) | find claims that cannot fail, refuted controls, and numbers in your text that contradict a verdict | *nothing* |
| [`history`](#the-three-verdicts) | what each claim said when it was judged, so that an edited claim is noticed | *nothing* |
| [`bestpractices`](bestpractices.md) | basic checks on the files of a simulation, taken from the best-practice papers. `relate` warns about the ones that fail | *nothing* |
| [`workflow`](#workflow) | the shared Snakemake rules: `from claimcheck.workflow import RULES`, then `include: RULES` | *nothing* |
| [`launchcheck`](launchcheck.md) | start a long job, and check after a minute that it is running | *nothing* |
| `rulings` | a list of decisions, and a check that no open question asks one again | *nothing* |
| `corpus` | many projects' graphs as one | `rdflib` |

Every command shows its arguments with `--help`, for example `python -m claimcheck.relate --help`.

A module marked *nothing* uses only the Python standard library. For `relate`, `croissant` and `belief` a test checks
that with every other package blocked.

---

### `relate`

Recomputes every claim in `context.toml` and gives a verdict for each.

```bash
python -m claimcheck.relate <project-dir> [<out.json>]   # default: results/claims.json
```

It prints what the [example project](#the-example-project) shows. The JSON has the estimate, the interval, the number
of independent units, the coverage of a join and the reason for each verdict. Both have the warnings, also about the
[checks for simulations](bestpractices.md) that fail. The run time grows with the number of independent units more than
with the number of claims: 7 claims took 3 s, and 22 claims over 15,501 units took 17 minutes.

A claim that cannot be tested as it is written, such as one with a misspelt method or two tables without a `join`, is
listed as a specification error, has `spec_error` in the JSON, and ends the command with exit status 1. Two claims with
the same `id`, or an `id` without quotes, stop it at once. `relate` does not see every mistake, so run `validate` too,
which also finds a misspelt key and a claim without a number.

In a rule of your own, write `python -m claimcheck.relate . {output} || test -s {output}`. Otherwise Snakemake deletes
the verdicts on all your claims when one of them has a mistake in it.

The bootstrap draws the units that you name in `resampling_unit`, and claimcheck never guesses them. A unit is
whatever your rows are independent across: a compound, a batch, a replica. Drawing single rows takes the rows as
independent, and they usually are not. In the example, 200 rows come from 160 compounds, and drawing rows makes the
two intervals 7% and 18% too narrow. A claim that is decided without a unit gets the advice `no_resampling_unit`.

With few units the interval is still too narrow: a true mean is refuted 16% of the time at 5 units and 7% at 20, where
5% is meant.

A comparison of two groups needs at least 5 units in each (`MIN_UNITS_PER_CLASS`), and so do `recall`, `precision` and
`f1` in their denominator: 3 hits among 200 compounds are 3 units. With fewer, the claim is `unverifiable` and has an
estimate but no interval, because every resample draws the same few units again. This is how often the interval
refuted a claim that was true, in 1,500 made-up datasets each:

| Units in the smaller group | 1 | 3 | 5 | 15 |
|---|---|---|---|---|
| `mean_diff` | 74% | 18% | 10% | 5% |
| `roc_auc` | 67% | 15% | 9% | 5% |

The limit of 5 is our choice: from there on the error falls only slowly. The permutation p has no such limit. With 1
to 5 units, 0 to 7% of the claims without any effect got a p of 0.05 or less.

A row whose value cannot be read is left out, and the verdict line says how many were (`dropped`). A row with a value
and a blank `resampling_unit` cell makes the claim `unverifiable`: label it (a case that belongs to no group is a
group of its own), or leave it out of the file on purpose.

```python
from claimcheck.relate import check, pearson, spearman, bootstrap_ci, ESTIMATORS
check(".")                     # the whole report as a dict
pearson(xs, ys)                # None where r is undefined, never 0.0
bootstrap_ci(pairs, clusters)  # (lo, hi, n_units) or None
```

Also public: `AGREES`, `REFUTED`, `UNVERIFIABLE`, `STATUS`, `N_BOOT = 2000`, `SEED = 20260815` (fixed, so two runs on
one dataset give one interval), and `MAX_INFORMATIVE_WIDTH = 1.0` (the [width limit](#the-three-verdicts) of a
correlation; override per claim with `max_ci_width`).

#### Multiplicity: families of claims

Test enough claims and some of them look good by chance. The usual corrections, Bonferroni or Holm, ask for a p of
alpha/m when there are m tests. The p of a correlation claim is a permutation p, the share of random shuffles that do
as well as your data, and it cannot fall below 1/(n_perm + 1), which is 1/2001 at the default of 2,000 draws. So among
more than about 100 tests at 0.05 no claim could pass, however strong its effect. Two keys are for this.

`n_perm = <int>` sets the number of draws for one claim, and the time grows with it. Holm over m tests at alpha needs
at least m/alpha - 1 draws: 500 tests at 0.05 need 9,999.

`family = "<name>"` puts a claim in a family. After every claim has its own verdict, `relate` adds to each member:

| field | meaning |
|---|---|
| `p_holm` | Holm's step-down adjusted p (Holm 1979, *Scand. J. Statist.* 6:65-70), valid under any dependence |
| `p_maxT` | Westfall-Young single-step max-statistic p (Westfall and Young 1993, *Resampling-Based Multiple Testing*), from one permutation applied to every claim in its block |
| `family_size` | members declared, including any that turned out untestable |
| `family_n_tested` | members with a p value |
| `p_maxT_within_block`, `maxT_block_size`, `maxT_n_blocks`, `maxT_draws` | see blocks below |
| `family_verdict`, `family_why` | the family verdict and its reason. Without `claimed_family_alpha` it is `unverifiable` |

A *block* is the set of members that share the dataset (or join), the resampling unit, the rows used, the method,
`tie_tol` and `n_perm`. They all get the same shuffles, because maxT compares each claim with the largest value that
any of them reaches in a shuffle. When a family spans several blocks, `p_maxT` is the value within the block times the
number of blocks (a Bonferroni step, our choice). A member without a permutation p, such as a sign test or a value
claim, is a block of its own. maxT keeps the chance of even one false hit in the family at alpha or below, under a
condition called subset pivotality, which holds when all members are tested against one shuffled outcome.

The family verdict compares `p_holm` (or `p_maxT` with `family_method = "maxT"`) with `claimed_family_alpha`:

- At or below it, on the side that the claim predicts: `agrees`.
- At or below it on the other side, or when the claim itself says that there is no effect: `refuted`. (`null_value` is
  where that lies: 0 for a correlation, 0.5 for a sign test or a ROC AUC.)
- Above it: `unverifiable`, because that does not show that there is no effect. So are a family of one, a family
  without any p, a claim that predicts no side, and members that disagree about the alpha or the method.

A family never changes a claim's own `verdict`, nor the totals `verdicts`, `levels`, `any_refuted` and
`any_unverifiable`. The report has a `families` summary when a family is declared.

```python
from claimcheck.relate import holm_adjust, maxT_adjust
holm_adjust([0.01, 0.04, 0.03, 0.005])   # [0.03, 0.06, 0.06, 0.02]
```

To add a statistic, write a function and one entry in `METHODS`. The entry says which `kind` the method computes, so a
claim that pairs it with the other kind is refused and not mislabelled.

[All methods](#methods) are in one table, with the keys that each of them reads.

---

### `dashboard`

The shared Snakemake rules `check_claims`, `belief` and `graph` write `results/dashboard.html`, one page that opens in
any browser and can be copied to another computer. Every claim has its figure, its interval drawn beside the claimed
value, and its verdict. Below them are the graph of what rests on what and the open questions.

```bash
claimcheck-dashboard <project-dir> [out.html]                    # static self-contained HTML
claimcheck-dashboard <project-dir> --serve --port 8765           # live HTTP server with ETag caching
claimcheck-dashboard --multi <dir1> <dir2> --out campaign_site   # multi-experiment campaign index
```

`--serve` listens on this computer only and has no login: whoever can open the page can run the workflow and use the
[language model keys](propose_and_mcp.md#the-same-from-the-dashboard-page) in the server's environment. To use it from
another computer, forward the port instead of binding to `0.0.0.0`:

```bash
ssh -L 8765:127.0.0.1:8765 <host>       # then open http://127.0.0.1:8765/ here
```

It answers to `localhost`, `127.0.0.1` and the `--host` name. Add another with `--allow-host <name>`.

To open the page in your browser as soon as it is built, pass `--open`, or set `CLAIMCHECK_OPEN_DASHBOARD=1` for a
Snakemake run.

---

### `figures`

One PNG per claim, drawn from the pairs its verdict was computed on, with its caption in a file beside it. The shared
`check_claims` rule runs it after `relate`. Without `<out-dir>` they go to `figures/claims` in the project, where the
dashboard looks for them.

```bash
python -m claimcheck.figures <project-dir> [<out-dir>]   # writes <claim id>.png, <claim id>.commentary.md and index.json
```

The figure has the data, the axes with their units, and a key where there is more than one thing to tell apart (groups
of points, two scores, an interval, a claimed value). Groups and values with few levels get two panels, a and b. There
is no title, no caption, no grid, no frame and no minor ticks. The size is 183 mm by 120 mm at 300 dpi. Text is 7 pt
unless a style sets a size, and lines are between 0.25 and 1 pt unless a style sets a wider axis line. The docstring
of `claimcheck/figures.py` says which of these numbers come from Nature's research figure guide and which are our
choice.

`<claim id>.commentary.md` is the caption: the claim, the estimate with its interval, the number of independent units,
the verdict, p and R squared, the files behind the points, what one point is, and what each colour and line means.
Without `matplotlib` the step prints a warning and exits 0, and the verdicts stand.

So that the figures of different projects look alike, name an `.mplstyle` file in `context.toml`:

```toml
[project]
figstyle = "styles/lab.mplstyle"      # relative to the directory holding context.toml; an absolute path also works
```

or in the environment variable `CLAIMCHECK_FIGSTYLE`. The key wins over the variable. A relative path starts at the
directory of `context.toml` for the key, and at the working directory for the variable (the project directory when
Snakemake runs the rule).

A style that is missing or cannot be read gives one `WARNING claimcheck.figures` line, and the figures are drawn
without it. A key that fails does not fall back to the variable.

A style can set the font, every text size, the ticks, the width of the axis lines, and the colours of faces, edges,
labels and ticks. It cannot change the points and their colours (`axes.prop_cycle` is not read), the y = x line,
`figure.figsize`, `savefig.dpi`, the grid, the frame, the minor ticks or `legend.frameon`.

Snakemake follows the `figstyle` key and not the style file. When the key changes, `check_claims` judges the claims
and draws the figures again. When you edit the style file, nothing runs: use `snakemake --forcerun check_claims`,
which also makes `belief`, `croissant`, `graph` and `dcat` out of date. A project with its own `claim_figures` rule
can redraw the figures alone with `snakemake --forcerun claim_figures`. Every entry of `index.json` names the style
that was used (`figstyle`, and the start of its sha256 in `figstyle_sha256`).

---

### `datasets`

Loads and checks each dataset. There is no command for it, `relate` calls it. It catches three mistakes that nobody
would notice.

The first: a file that somebody put there by hand changes. `origin = "computed"` means that a step of your workflow
made the file, and Snakemake has a record of that. `origin = "manual"` means that a person put it there and nothing is
recorded, so the dataset must declare `source`, `retrieved` and `sha256`. That digest (a fingerprint of the bytes) is
checked on every load, and a file that does not match stops the run. It covers one file, so give each file that was
put there by hand a dataset of its own:

```
error: dataset 'affinity': data/experimental_affinity.csv is not the file
  that was checked in.
    declared sha256 04f04544b610be73...
    actual   sha256 c80147053b109ded...
  If the new file is the right one, put the actual sha256 in context.toml.
  If not, bring the old file back.
```

(The two digests are printed in full.)

`origin` has no default, because a default would pick the weaker of the two kinds of evidence.

The second: a join invents rows. When ten rows and ten others share one key, a join makes a hundred pairs that nobody
measured together. So a blank or repeated key is not resolved: the claim becomes `unverifiable`, with the reason. The
result also says how much of the join matched, because a correlation over the 40% with a partner is not one over all
your compounds:

```json
{"key": "complex_name", "left": "energies", "right": "affinity",
 "n_left": 200, "n_right": 200, "refused": null,
 "n_matched": 200, "n_left_unmatched": 0, "n_right_unmatched": 0, "coverage": 1.0}
```

The third: a table has two columns of the same name. That is fine while they hold the same values, as they often do in
a joined table. If they differ, nobody can say which one a claim means, so the run stops and names the line.

Public: `load(root, spec)`, `join(left, right, key) -> (pairs, report)`, `sha256(path)`, `DatasetError`.

---

### `units`

Converts a number from one declared unit to another, or raises `UnknownUnit`. It never returns the number unchanged
because it lacks a factor.

```python
from claimcheck.units import convert, compatible, UNITS, UnknownUnit

convert(1.0, "kcal/mol", "kJ/mol")     # 4.184
convert(1.0, "eV", "kcal/mol")
# UnknownUnit: 'eV' is a energy and 'kcal/mol' is a molar energy; that is a change
# of quantity, not a conversion, and this module will not do it silently
```

`compatible(a, b)` says whether two columns in these units can be related, with a sentence that you can print:

```python
compatible("kcal/mol", "kJ/mol")
# (True, 'kcal/mol and kJ/mol are both molar energy, factor 4.184')
compatible("kcal/mol", "nm")
# (True, 'kcal/mol is a molar energy and nm is a length — different quantities,
#         so any slope between them carries units and is not a conversion factor')
compatible(None, "nm")
# (False, 'no unit declared for x')
```

`UNITS` is small on purpose, one entry for each unit that was needed so far: `1`, `g/mol`, `Da`, `kcal/mol`, `kJ/mol`,
`eV`, `log10(1/M)`, `pKD`, `pKi`, `pIC50`, `nm`, `0.1 nm`, `ps`, `ns`. `None` means not declared, and never
dimensionless: write `"1"` for that. The spelling follows UDUNITS-2, the usual convention for writing units as text.

`relate` asks for a unit on every column of a claim, but most methods do not compare them. A correlation is the same
on any scale, so an energy in eV beside one in kcal/mol, a factor of 23.06 apart, gives the same verdict and nobody
notices. Call `compatible` or `convert` in the script that writes the table, because nothing else does.

---

### `labels`

A hit rate means little without the rule that says what a hit is. `LabelRule` holds that rule, and `rate` returns the
two together.

```python
from claimcheck.labels import LabelRule, rate

rule = LabelRule(name="top_decile", assay="biophysical_binding", endpoint="pKD",
                 statement="pKD >= 6.0 measured by SPR at 25 C")
rate(12, 100, rule)
```

```python
{'n_positive': 12, 'n_total': 100, 'rate': 0.12,
 'label_rule': 'top_decile (biophysical_binding, pKD)',
 'label_name': 'top_decile', 'label_assay': 'biophysical_binding',
 'label_endpoint': 'pKD', 'label_statement': 'pKD >= 6.0 measured by SPR at 25 C',
 'label_thresholdable': True, 'label_citation': None, 'label_note': None}
```

`rate()` never returns a bare number, because a number loses its definition in the next line of code. `comparable_to`
says whether two rates can stand side by side. A pKD threshold and a call from a dose-response curve cannot:

```python
rule.comparable_to(LabelRule(name="hts_hit", assay="hts_dose_response",
                             endpoint="pIC50", statement="pIC50 >= 6.0"))
# (False, 'top_decile is biophysical_binding and hts_hit is hts_dose_response;
#          rates from different assays are not comparable')
```

`name`, `assay`, `endpoint` and `statement` are required, and an empty one raises `UnusableLabelRule`. Set
`thresholdable=False` when the data came as yes or no, so that nobody varies a threshold that does not exist.

---

### `belief`

`relate` judges each claim on its own, but claims rest on each other. In the example the first claim holds, and the
assumption under it, that the energy measures how strongly a ligand binds and not how large it is, is refuted. Nothing
in `claims.json` connects the two. The `[belief]` table does.

```bash
python -m claimcheck.belief <project-dir> [<out.json>] [--owner-root <dir>]   # default: results/belief.json
```

```
  affinity (rests on measured_affinity): nothing in doubt
  energies (rests on energy): 2 caveat(s)
      [assumed] docked_pose --approximates--> crystal_pose
                taken as true, never tested
      [falsified] energy --approximates--> interaction_strength
                tested and found to be false
                recomputed from energies.e_int_kcal ~ energies.n_lig_atoms
  OPEN  [assumed] docked_pose --approximates--> crystal_pose
  OPEN  [assumed] older_docking_score --approximates--> interaction_strength
  6 claim(s) over 6 node(s), 2 delivery(ies), 2 open question(s) -> results/belief.json
```

Three things to see there:

- Warnings travel. The one about the docked pose is two steps away, and no relationship in the project mentions poses.
- They stop. The example also declares `energy --supersedes--> older_docking_score` and an assumption about
  `older_docking_score`, with the same predicate and object as the refuted claim. That warning does not arrive: a
  replacement does not inherit the doubts about what it replaced.
- They pick an end. `affinity` is the yardstick that the energy was judged against. A refuted energy says nothing
  against it, so `affinity` gets no warning.

A claim is `subject --predicate--> object` with a status. With `tested_by`, the `id` of a relationship or its
`"x ~ y"`, the recomputed verdict sets the status. A `status` written beside it is refused, because somebody would
believe it.

Several projects can share a claim, and then one of them decides it. The others write the same claim with
`defined_in = "<folder of that project>"` in place of a status. The folder is looked for beside your project, and in
every folder that you name with `--owner-root`.

```python
from claimcheck.belief import BeliefGraph
g = BeliefGraph.from_project(".")

g.knows("energies")         # True. Is this name joined to the graph at all?
g.caveats_on("energies")    # a dict per warning that belongs beside a number from it
g.open_questions()          # a dict per claim with an experiment still waiting
g.stale_if("docked_pose")   # ['energy']. Recompute these if this changes.
g.in_doubt("energy")        # ['crystal_pose', 'docked_pose', 'interaction_strength',
                            #  'measured_affinity']
g.contradictions()          # triples asserted under more than one status; [] here
g.summary(); g.report()     # counts, and everything as JSON
```

`stale_if(name)` lists what has to be recomputed when `name` changes. `in_doubt(name)` lists what `name` rests on:
when one of those is refuted, the numbers of `name` must say so. [The predicate table](#13-predicates) has a column
for each.

`caveats_on` includes `falsified` claims and `open_questions` does not: they were tested, so nothing is left to do.

Also public: `Claim`, `Node`, `bearers(claim)` (the end that a warning belongs to), `check_claim`,
`BeliefGraph.from_dict`, `.supports_edges()`, `.stale_table()`, `BeliefError`.

---

### `vocabulary`

The closed word lists, with the reason for each classification beside it. It imports nothing, not even the rest of
`claimcheck`. The tables are in [The closed vocabulary](#the-closed-vocabulary).

The tuples `OPEN_QUESTION`, `CARRIES_CAVEAT`, `EVIDENCE_REQUIRED`, `PROPAGATES_STALENESS` and `DISAGREE` are computed
from them. `DISAGREE` holds the predicates whose two columns differ, which is one today.

---

### `jobs`

Snakemake's record says what ran. It does not say why the run was started, what would have counted as success, written
down before it ran, or what the verdict was. For work that you hand to a cluster scheduler yourself, Snakemake has no
record at all.

Write one JSON object per line and point `[jobs]` at the file. One record of the example, broken over several lines:

```json
{"id": "score-2026-08-05",
 "question": "does the energy rank the complexes by their affinity, and not by their size?",
 "expected": ["results/ordering.csv"], "check": "python -m claimcheck.relate .",
 "verdict": "refuted", "generated": [],
 "started": "2026-08-05T11:02:00", "ended": "2026-08-05T11:39:00",
 "note": "Made up. The run finished, and the order follows the size. That is a result, not a crash."}
```

```python
from claimcheck.jobs import JobLog
JobLog.from_project(".").summary()
```

```python
{'jobs': 3,
 'by_verdict': {'agrees': 1, 'refuted': 1, 'unadjudicated': 1},
 'adjudicable': 2,
 'nothing_declared_to_check': 1,
 'superseded': 0,
 'questions_recorded': 3,
 'verdict_statuses': {'agrees': 'measured', 'refuted': 'falsified',
                      'unverifiable': 'untested'}}
```

`nothing_declared_to_check` is counted apart from failures. A job for which nobody wrote down what would count as
success has not failed, and a list that mixes the two is soon ignored. `JobLog.undeclared()` returns them.

A record in one of these states is refused, and so are a line that is not a JSON object and an `id` that occurs twice:

| refused | why |
|---|---|
| no `id` or no `question` | the scheduler can tell you later that something ran, and never why |
| a `verdict` outside the three words | they are the words of `relate` |
| a `verdict` with no `expected` and no `check` | no check on it could have failed |
| `verdict: "agrees"` with declared outputs missing | a pass says that the criterion was met, and an exit status of 0 does not say that |
| `generated` files listed and no verdict | somebody looked, so say what they concluded |

```bash
python -m claimcheck.jobs <project-dir> [<out.ttl>]     # or: emit jobs
```

The output is in PROV-O, the W3C vocabulary for who did what, when, and what came out of it:

```turtle
<.../job/score-2026-08-05> a prov:Activity ;
    dct:description "does the energy rank the complexes by their affinity, and not by their size?" ;
    prov:qualifiedAssociation <.../job/score-2026-08-05/association> ;
    cc:verdict "refuted" ; cc:status "falsified" .

<.../job/score-2026-08-05/criterion> a prov:Plan ;
    rdfs:label "acceptance criterion for score-2026-08-05" ;
    dct:description "python -m claimcheck.relate ." ;
    dct:requires "results/ordering.csv" .
```

An expected output goes on the plan, under `dct:requires`. Only a confirmed one becomes `prov:generated`, which says
that the file exists. Otherwise every failed job would publish files that are not on disk.

`jobs` keeps no record of a run itself. Snakemake does, and `grading` reads it. Public: `Job`, `JobLog`, `check_job`,
`JobError`, `VERDICTS`, `build`, `render`.

---

### `grading`

`relate` says whether a claim holds, and nothing about the file behind it. `grading` says what is known about how that
file came to exist. It reads Snakemake's record of its runs and writes nothing into it.

```bash
python -m claimcheck.grading <project-dir>              # grade everything
python -m claimcheck.grading <project-dir> --check      # exit 1 if any is not quotable
python -m claimcheck.grading <project-dir> --reproduce  # re-run in a COPY first; exit 1 if a file differs
python -m claimcheck.grading <project-dir> --vanished   # what did it make that is now gone?
python -m claimcheck.grading <project-dir> --json OUT
```

```
REFUSED   data/energies.csv
            grade: NONE
            on disk, and Snakemake has no record of a run that made it. If a rule
            makes it, run `snakemake -c1 --force data/energies.csv`. If none does, write one.
QUOTABLE  results/claims.json
            grade: EXECUTED
            rule:  check_claims
            produced by a completed run of rule 'check_claims'; not re-run and compared.

5 of 7 quotable (EXECUTED: 5, NONE: 2)
```

| grade | |
|---|---|
| `NONE` | on disk, and Snakemake has no record of a run that made it |
| `DECLARED` | a run that should have made it did not finish, or it finished and the file is gone |
| `EXECUTED` | a completed run of a rule produced it |
| `REPRODUCED` | run again in a copy of the project, with the same bytes |
| `VERIFIED` | reproduced, and every recorded input is still what the run read |

`EXECUTED` is not `REPRODUCED`. A workflow engine that says "nothing to be done" has compared times and has not opened
the file. Only `--reproduce` gives the top two grades. It copies the project without `.snakemake` to a temporary
folder, deletes the files there and runs their rules again.

A file is quotable when its grade is `EXECUTED` or better and the record still describes it. A record is `stale` when
an input changed since the run, when the file is newer than the run, or when `--reproduce` got other bytes. Snakemake
keeps no checksum for an input over 1 MB, so such an input is judged by its modification time: one that was replaced
by an older file is not noticed. An input that is a folder is not checked, as long as it is there.

`--vanished` is the only option that sees a deletion. The others look at the files that are there:

```
VANISHED  results/dcat.ttl
            made by rule 'dcat'; regenerate with `snakemake -c1 results/dcat.ttl`

1 of 5 recorded output(s) are no longer on disk
```

Without any Snakemake record it says that there is nothing to compare against, and exits 1. Two more options check
other things: `--origins`, whether the `origin` of each dataset agrees with the rules of the workflow, and
`--crashed`, whether the log of a rule shows a crash.

Public: `Grade` (with `.quotable`, `.render()`), `grade`, `grade_all`, `quotable`, `report`, `targets`,
`recorded_outputs`, `vanished`, `run_record`, `unfinished`, `reproduce`, `digest`, `GRADES`, `QUOTABLE_FROM`,
`ReproduceError`.

---

### `emit`

One command for every output format.

```bash
python -m claimcheck.emit --list
python -m claimcheck.emit <format> <project-dir> [<out>]   # no <out> prints to stdout
```

```
  belief       what rests on what, and what a refutation puts in doubt
  croissant    MLCommons Croissant 1.1 — how to READ the dataset
  dcat         W3C DCAT — how to FIND the dataset, for a catalogue
  evi          two rules that let reasoning software pass a refutation on
  graph        claims, columns and files as a graph (RDF)
  jobs         why each job was run and what came of it (PROV-O)
  psdi         a catalogue record for PSDI, the UK's Physical Sciences Data Infrastructure
  rocrate      RO-Crate 1.1 — the whole directory, named and hashed
```

When a package is missing, the same command says how to install it:

```
! psdi         a catalogue record for PSDI, the UK's Physical Sciences Data Infrastructure
               needs the 'psdi' extra — pip install rdflib pyshacl
! rocrate      RO-Crate 1.1 — the whole directory, named and hashed
               needs the 'rocrate' extra — pip install rocrate roc-validator
```

```
$ python -m claimcheck.emit nope .
error: no format named 'nope'. Known: belief, croissant, dcat, evi, graph, jobs, psdi, rocrate
```

You can add a format without changing this package. An emitter is a function `render(root) -> str`. A package that
registers one in the `claimcheck.emitters` entry-point group (how Python packages announce plugins) shows up in
`--list`. If it has a parameter `out_dir`, it gets the folder that the file goes to, for the links in it. Public:
`available()`, `get(name)`, `emit(name, root)`, `EmitError`, `ENTRY_POINT_GROUP`.

---

### `croissant`

Croissant is a format from MLCommons that tells a program how to load a dataset: which files, which columns, what
type, how to extract them. It is written in JSON-LD: JSON in which each name stands for a web address that defines it.

```bash
python -m claimcheck.croissant <project-dir> [<out.json>]   # default: results/croissant.json
```

`claimcheck` writes Croissant 1.1 and adds two things under an address of its own. Croissant 1.1 has no field for a
unit, which we checked in the specification. And it says what a dataset is, not what anybody claims about it, so each
checked relationship stands beside it with its verdict and the place of its evidence.

```json
{
  "@type": "cr:Field",
  "@id": "data_energies_csv_records/e_int_kcal",
  "name": "e_int_kcal",
  "description": "Interaction energy between the ligand and its pocket. Lower is stronger.",
  "dataType": "sc:Float",
  "source": {"fileObject": {"@id": "data_energies_csv"},
             "extract": {"column": "e_int_kcal"}},
  "https://w3id.org/claimcheck/ns#unit": "kcal/mol",
  "https://w3id.org/claimcheck/ns#unitSystem": "UDUNITS-2"
}
```

Each file says whether it was computed or put there by hand, because the two do not deserve the same trust:

```json
{
  "@type": "cr:FileObject", "@id": "data_experimental_affinity_csv",
  "contentUrl": "../data/experimental_affinity.csv",
  "sha256": "04f04544b610be73d418899917bd9cbfba50c95b1c93bb3fc41cabee2dd8e7a7",
  "https://w3id.org/claimcheck/ns#origin": "manual",
  "https://w3id.org/claimcheck/ns#manualSource": "made up by make_data.py, in place of a table that somebody exported by hand",
  "https://w3id.org/claimcheck/ns#retrieved": "2026-12-30"
}
```

`contentUrl` is `../data/…` and not `data/…`, because a Croissant reader starts from the folder of the JSON-LD file
and not from the top of the project. With the wrong path the file is still valid and gives no rows, which is what
[`conform`](#conform) looks for. Column types are read from the data, by the function that [`scaffold`](#scaffold)
also uses.

Without the additions it is ordinary Croissant. Public: `build(root, claims_path=None, out_dir=None)`,
`render(root, out_dir=None)`, `sha256`.

---

### `dcat`

DCAT is the W3C vocabulary for catalogue entries: title, publisher, licence, keywords, download links. `data.gov`,
`data.europa.eu` and institutional repositories use it. The output is Turtle (`.ttl`), the usual text format for RDF,
in which every fact is a subject, a predicate and an object.

```bash
python -m claimcheck.dcat <project-dir> [<out.ttl>]     # or: emit dcat
```

Croissant tells a program how to read a dataset, and DCAT tells a search index how to find it. What `claimcheck` knows
goes where other programs look for it: the digest into `spdx:checksum`, as in the European profile DCAT-AP, and into
`dct:provenance` whether the file was computed or, as here, copied by hand:

```turtle
<https://w3id.org/claimcheck/exp/made_up_energy_vs_affinity/distribution/data_experimental_affinity.csv> a dcat:Distribution ;
    dct:provenance "Manually imported. Source: made up by make_data.py, in place of a table
                    that somebody exported by hand. Retrieved: 2026-12-30." ;
    dct:title "experimental_affinity.csv" ;
    spdx:checksum <https://w3id.org/claimcheck/exp/made_up_energy_vs_affinity/checksum/data_experimental_affinity.csv> ;
    dcat:byteSize "3430"^^xsd:nonNegativeInteger ;
    dcat:downloadURL "../data/experimental_affinity.csv" ;
    dcat:mediaType "text/csv" .
```

The name of the project is part of these addresses, so a catalogue can hold two projects that both have a
`data/x.csv`. `graph`, `psdi` and `jobs` do the same.

The number of claims that were checked, refuted and unverifiable goes under `claimcheck`'s own address. DCAT has no
place for it, and a term such as `dcat:refuted` would look like a standard that does not exist.

`readback(path)` asks what a validator does not: can somebody who holds only this file get the data that it names? It
looks up each relative `downloadURL` from the folder of the file, the only starting point there is, and returns
`(complaints, number_dereferenced)`. No complaints about zero files is not a pass.

---

### `graph`

Columns, claims and digests as one RDF file, made from `results/croissant.json` and `results/claims.json`.

```bash
python -m claimcheck.graph <project-dir> [<out.ttl>] [--owner-root <dir>]   # default: results/graph.ttl
```

```
  results/graph.ttl  —  155 triples, 10 node kind(s): Artefact, Claim, Dataset,
  Evidence, Field, FileObject, Method, Node, Ontology, Relationship
```

Of four things that could be described, two belong in a graph:

| level | holds | lives in |
|---|---|---|
| rows | the numbers | the CSV, never the graph |
| schema | one node per column | RDF, and Croissant's `cr:Field` |
| claims | relationships, evidence, verdicts | RDF |
| execution | who made the file, from what | Snakemake's record, and nowhere else |

A table of a million rows would be five million facts that answer nothing the CSV does not. The columns hold the graph
together: Croissant gives each an identifier and points at its file with the digest. So "where is this evidence from?"
is a walk from a DOI and a figure number to a named column, in a named file, with its digest.

The belief layer uses the verbs of EVI, the Evidence Graph Ontology, a published vocabulary for which evidence
supports or challenges which claim. A program that draws conclusions from RDF (a reasoner) can then work out by itself
what a refutation puts in doubt. It finds less than `belief.caveats_on`, for three reasons that the docstring of
`claimcheck/graph.py` gives.

---

### `evi`

The two rules by which a refutation spreads through the graph, in a file of their own.

```bash
python -m claimcheck.emit evi <project-dir> [<out.ttl>]
```

```turtle
@prefix evi: <https://w3id.org/EVI#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .

<https://w3id.org/EVI> rdfs:comment "Two axioms of EVI 1.6 restated verbatim so
    that a graph emitted by claimcheck propagates a refutation under a reasoner
    that does not resolve https://w3id.org/EVI. Nothing here is claimcheck's own;
    see claimcheck/evi.py." .

evi:indirectlyChallenges a owl:ObjectProperty ;
    owl:propertyChainAxiom ( evi:directlyChallenges evi:supports ) .

evi:supports a owl:ObjectProperty,
        owl:TransitiveProperty .
```

Support passes through any number of steps, and whoever challenges one step challenges everything that rests on it.
The rules are EVI's and not ours. `graph.ttl` imports EVI, so you need this file only where the network is off, or to
read the rules. They are the same for every project, and `render(root)` ignores `root`.

---

### `psdi`

PSDI is the UK Physical Sciences Data Infrastructure. It publishes rules for the records in its catalogue, in SHACL, a
language for conditions that an RDF document must meet. This module writes such a record and checks it with `pyshacl`
against a copy of the rules under `claimcheck/resources/psdi/`, pinned to an upstream commit.

```bash
python -m claimcheck.emit psdi <project-dir> [<out.ttl>]
python -m claimcheck.psdi --check <project-dir>     # the conformance report
python -m claimcheck.psdi --selftest                # proof the checker can fail
```

This is a second document and not an option of `dcat`. PSDI's shapes (its sets of conditions) are closed: a record may
hold only what they list. `spdx:checksum` and even W3C's own `dcat:distribution` are refused and not ignored, and the
plain DCAT of the example breaks the rules 25 times.

```json
{
  "validator": "pyshacl against PSDI's published shapes",
  "shapes_commit": "94855caf4e3d",
  "fully_conforms": false,
  "passed_excluding_exemptions": false,
  "crashed": false,
  "exempt_violations": [
    "IdentifierPropertyShape: Less than 1 values on <...>->dcterms:identifier",
    "LogoURLPropertyShape: Less than 1 values on <...>->psdiDcatExt:logoURL",
    "DisplayPriorityPropertyShape: Less than 1 values on <...>->psdiDcatExt:displayPriority"
  ],
  "real_violations": [
    "KeywordPropertyShape: Less than 1 values on <...>->dcat:keyword  [declare
     `keywords = [...]` under [project] in context.toml — this one is not invented for you]"
  ]
}
```

Three conditions cannot be met and are exempt. The identifier must carry a UUID that PSDI issues, and nobody here has
a true value for the logo URL and the display priority, which are about how the catalogue looks. Only a missing value
is exempt. An invented identifier or a priority that is not a number still fails:

```
  PASS  a conformant record passes
  PASS  an invented identifier is refused by the exemption's scope
  PASS  a record with no keyword fails

selftest: PASS  (shapes 94855caf4e3d)
```

Two more things are not done to make a record pass. It has no checksum, because PSDI allows only SHA-1 and we compute
SHA-256; the digest is in the other formats. And no keyword is invented: without `[project].keywords` the report names
the file and the key, which is the one real violation above.

A crash is never a pass: `Conformance.passed` is false whenever `crashed` is true. Public: `build`, `render`,
`validate(graph)`, `check(root)`, `check_file(path)`, `Conformance`, `shapes_commit()`, `EXEMPT`, `EXEMPT_CONSTRAINT`,
`SHAPES_FILE`, `PROFILE`, `UndeclarableValue`. Optional catalogue fields go in a [`[psdi]` table](#psdi-optional).

---

### `rocrate`

RO-Crate is a convention for packing a whole folder, for example to deposit it in a repository. One JSON-LD file at
its top, `ro-crate-metadata.json`, names every file with its digest. `rocrate`, the reference implementation, writes
it, and `roc-validator` checks it.

```bash
python -m claimcheck.rocrate <project-dir>        # writes ro-crate-metadata.json
python -m claimcheck.rocrate --check <crate-dir>  # runs roc-validator, needs the network
python -m claimcheck.rocrate --selftest
python -m claimcheck.emit rocrate <project-dir>   # to stdout
```

```
  ro-crate-metadata.json  —  RO-Crate 1.1, 11 file(s), 13 entities
```

Three things to know:

- The version is always given. `ROCrate()` on its own makes version 1.2, so an update of the library could change what
  we publish without anybody deciding it. `RO_CRATE_VERSION = "1.1"` is the decision, and a test checks it.
- `sha256` is declared, or it would get lost. None of the 2,627 terms of RO-Crate 1.1 is a checksum. A program that
  follows the standard drops an undeclared name, while `json.loads`, which is how anyone would look, still shows it.
  `EXTRA_TERMS` gives it its meaning, from SPDX.
- The folder that holds the metadata file is the crate. Every name in it is relative to that folder, so `write()`
  refuses to put the file anywhere else.

`--check` runs the validator, which needs the network: it fetches a definition from w3id.org each time. Without one it
reaches no verdict and says `crashed`. An issue about a connection, or about a context that it could not retrieve, is
about the network and not about the crate. The example fails because it declares no licence:

```json
{"profile": "ro-crate-1.1", "passed": false, "crashed": false,
 "checks_run": 43, "checks_failed": 1,
 "issues": ["REQUIRED: The Root Data Entity MUST have a `license` property
             (as specified by schema.org)."]}
```

A pass at the level `REQUIRED` says that the crate is well formed, and not that it tells you much.
`readable(metadata)` compares each entry with the file on disk, its size and its digest. `--selftest` breaks a small
crate in these ways and shows that each is caught:

```
  PASS  a crate at the root of what it describes reads back
  PASS  the same crate one directory away is caught
  PASS  writing a crate away from its root is refused
  PASS  a digest that does not describe the bytes is caught
  PASS  a missing crate is not a pass (crashed=True)

selftest: PASS  (RO-Crate 1.1)
```

Public: `build(root, name=None, description=None, license_url=None, exclude=())`, `write(root, out=None)`, `render`,
`validate(crate_dir)`, `readable(metadata)`, `payload`, `root_dataset`, `Conformance`, `CrateError`,
`RO_CRATE_VERSION`, `EXTRA_TERMS`, `MEDIA_TYPES`, `SKIP_DIRS`.

---

### `conform`

Goes through all the published metadata in a folder and asks two questions about each file: does a validator accept
it, and can a program get the data out of it? The answers are never merged, because a file can pass the first and fail
the second: a Croissant file with a wrong path is valid and gives no rows.

```bash
python -m claimcheck.conform <tree-or-file>
python -m claimcheck.conform --json <tree>
python -m claimcheck.conform --selftest
```

```
PASS    croissant validates=PASS    reads=PASS    results/croissant.json
          mlcroissant, 2 record set(s) read
UNKNOWN dcat      validates=UNKNOWN reads=PASS    results/dcat.ttl
          plain DCAT has no official rules to check against. `claimcheck.emit psdi` writes one that has; 2 file(s) really opened

2 metadata document(s) of 5 file(s) — {'PASS': 1, 'UNKNOWN': 1}
declared versions: {'croissant 1.1': 1, 'dcat plain': 1}
UNKNOWN is not a pass: those files could not be checked in full. --json gives the full reason.
```

There are four outcomes, and `UNKNOWN` is not a pass:

| | |
|---|---|
| `PASS` | both questions were answered, and both answers are good |
| `FAIL` | something ran and said no |
| `UNKNOWN` | no verdict: the file cannot be classified, the validator is not installed, or it crashed |
| `SKIP` | the file is not metadata |

A crash is `UNKNOWN` and never `FAIL`, because a validator that broke says nothing about your file. A file is
recognised by what is in it and never by its name: Croissant by `conformsTo` with mlcommons or by a `recordSet`, a
crate by the descriptor that its specification requires, and DCAT by its namespace.

```
  PASS  a Croissant whose data is where it says reads  (PASS/PASS)
  PASS  the same Croissant one directory away VALIDATES AND CANNOT BE READ  (PASS/FAIL)
  PASS  a truncated document is UNKNOWN, not silently skipped  (UNKNOWN)
  PASS  ordinary JSON is SKIP, not a pass  (SKIP)
  PASS  the sweep counts the validates-but-unreadable case separately (1 of 3)
  PASS  an empty sweep says nothing was examined rather than reporting health

selftest: PASS
```

It exits 1 if anything is `FAIL` or `UNKNOWN`, and 2 if there is no such folder. Public:
`sweep(root, suffixes=None)`, `check_one(path)`, `classify(path)`, `format_report(report)`, `Finding`,
`Unreadable`, `PASS`/`FAIL`/`UNKNOWN`/`SKIP`, `CANDIDATE_SUFFIXES`.

---

### `workflow`

The Snakemake rules `check_claims`, `belief`, `croissant`, `graph` and `dcat`, for the `Snakefile` of any project:

```python
from claimcheck.workflow import RULES
include: RULES
```

Snakemake reads these lines itself, so install it in the same environment as claimcheck.

The rules run their commands with the Python that the environment variable `CLAIMCHECK_PY` names. Without it they take
a `PY` that the `Snakefile` sets above these lines, and otherwise the Python that runs Snakemake. If claimcheck is
installed, that Python needs it too, in the same version, with the packages for the figures and formats that you want.
If it only works after a `shell.prefix`, put that above these lines as well. If the `Snakefile` names one container for
all its rules, these still run outside of it. If its `PY` is only in there, name a Python outside in `CLAIMCHECK_PY`.

A checkout, also after `pip install -e .`, works with any Python that has the packages. If the one that runs Snakemake
lacks `rdflib`, which `graph` and `dcat` need, the rules look in the conda environments next to it, and take the first
that has it.

An error from `validate` stops `check_claims`. If you have many old projects and cannot repair them all now, write
down the mistakes that they have today: `python -m claimcheck.validate --tree <projects> --write-baseline <file>`. Put
the path of that file into `CLAIMCHECK_BASELINE`, and only new mistakes stop the rule. Without the variable the file
`claimcheck/baselines/column_refs.json` in the package is used, if you put one there.

A program of yours can run each time Snakemake has written `results/graph.ttl`, to renew a page about all your
projects, for example.
Save it as `~/.config/claimcheck/after_result`, or name it in `CLAIMCHECK_AFTER_RESULT`, and make it executable. It
gets the folder of the project as its argument. If it fails, you see a message, and the results stay.

---

### `scaffold`

Makes a working project from one or more CSV files.

```bash
python -m claimcheck.scaffold <new-dir> data.csv [more.csv ...] [--name <name>] [--force] [--no-multi-agent]
python -m claimcheck.scaffold --init <new-dir> [data.csv ...] [--name <name>] [--force]
```

`--init` starts one without data. Both forms also write what several AI agents need to work on a project together,
after the scheme that Anthropic published for that: a `[research]` table in `context.toml`, `AGENTS.md`, a plan to
fill in (`research/plan.md`) and a log of who was asked to do what (`research/subagents.jsonl`). `python -m
claimcheck.bestpractices --paper multi_agent_research --root <new-dir> --severity must` checks a project against the
scheme ([its page](bestpractices.md)). The first form leaves all of it out with `--no-multi-agent`.

With a CSV of five rows and three columns, one of them with numbers:

```
$ python -m claimcheck.scaffold /tmp/cc-new /tmp/tiny.csv
  /tmp/cc-new  —  1 dataset(s), 5 row(s), 3 column(s)
    data/tiny.csv                         5 rows  sha256:f2ae3cd3d24c…
  1 numeric column(s) with NO declared unit: tiny.energy
  -> every relationship touching one returns `unverifiable` until you declare it.
  multi-agent research files: AGENTS.md, research/plan.md, research/subagents.jsonl
  0 relationships: the template in context.toml is commented out, because
     `claimed` is a number only you can supply.

  Next: fill in units and a claim in context.toml, then run
    python -m claimcheck.validate /tmp/cc-new
    python -m claimcheck.relate /tmp/cc-new
```

It writes `context.toml`, `data/` with a copy of your CSV files, a `Snakefile` and a `README.md`, besides the files
for agents. With Snakemake installed, `snakemake -c1 --forcerun check_claims` runs all the steps.

It guesses no unit and invents no claim. That a column called `energy` is in kcal/mol is for a person to say, so the
column gets a note instead:

```toml
[[variables]]
dataset = "tiny"
name = "energy"
description = "sc:Float, inferred from 5 of 5 non-empty value(s) in data/tiny.csv. Replace this with what the column means."
# NO UNIT DECLARED. Add one, such as unit = "kJ/mol", or "1" for a number without a unit.
```

A `[[relationships]]` block needs `claimed`, and a CSV does not say what anyone claimed. So the file holds a template,
commented out, that names real columns of your data. With two files, `x` is in the first and `y` in the second, and
`join` is a column that both have.

What the data can say, it reads: the type of each column, the number of rows and values, and the digest of every file.
An empty file, a header without rows, a column name that is blank or occurs twice, a file separated by tabs, and one
that is not UTF-8 are refused with a message, before anything is written.

To start in a folder that already holds files, add `--force`. Every file that is there is kept. A folder with a
`context.toml` is refused, because a new one would erase its claims.

Public: `scaffold(directory, data, *, name=None, force=False, multi_agent=True) -> dict`, `init_project(directory,
data=None, *, name=None, force=False) -> dict`, `build_context(name, datasets, *, multi_agent=True)`,
`build_research_toml()`, `build_research_plan(name, datasets)`, `AGENTS_MD`, `ScaffoldError`, `SNAKEFILE`, `README`.

---

### `namespace`

The one place where the address that `claimcheck`'s identifiers start with is written down.

```python
from claimcheck.namespace import BASE, NS, RESOLVES
BASE      # 'https://w3id.org/claimcheck/'
NS        # 'https://w3id.org/claimcheck/ns#'
RESOLVES  # False
```

These addresses do not lead anywhere yet, which is allowed and common. A redirect on `w3id.org` is registered by pull
request, and nobody has filed one. `RESOLVES` says so, and once it is `True` a test requires the addresses to work.

---

## The closed vocabulary

Three lists in `claimcheck/vocabulary.py`. A word that is not in them is refused when the file is read, so a typing
error cannot make a new entry.

### 7 statuses

How well a claim is supported. Each status answers three questions: must the claim have evidence, is there still an
experiment to do, and must a warning go with every number that rests on it?

| status | means | evidence required | open question | carries a warning |
|---|---|---|---|---|
| `measured` | we measured it here, and the evidence says where | yes | no | no |
| `published` | someone else measured it; the evidence is a citation | yes | no | no |
| `by_construction` | true by how the thing is built, which is a definition and not evidence | no | no | no |
| `assumed` | taken as true, never tested | no | yes | yes |
| `contested` | evidence exists on both sides | yes | yes | yes |
| `falsified` | tested and found to be false | yes | no | yes |
| `untested` | not tested, or the test could not tell | none allowed | yes | yes |

The last two columns differ for one status. A `falsified` claim leaves no experiment to do, because the answer is
known. But a reader has to know when a number was computed with a method that was proven wrong.

### 13 predicates

The verb in `subject --predicate--> object`. Each one answers two questions: when one end changes, what has to be
recomputed (goes stale), and when a claim is refuted, whose numbers must say so (doubt)?

| predicate | means | goes stale | doubt lands on |
|---|---|---|---|
| `approximates` | subject is a cheaper or rougher stand-in for object's physics | subject | subject |
| `is_cheaper_surrogate_for` | subject is run instead of object to save time | subject | subject |
| `is_distilled_from` | subject learns object's labels and cannot exceed it | subject | subject |
| `depends_on` | subject's value changes if object changes | subject | subject |
| `is_precondition_of` | object is meaningless unless subject holds first | object | object |
| `is_validated_against` | subject's correctness is judged by comparing it to object | subject | subject |
| `rescues_ranking_errors_of` | subject recovers items object ranks wrongly | subject | subject |
| `preserves_ordering_of` | subject reproduces object's ordering | subject | subject |
| `shares_approximation_with` | both make the same assumption, so agreement between them is not independent evidence | nothing | both ends |
| `supersedes` | subject replaces object; records that a replacement happened | nothing | nowhere |
| `is_invalidated_by` | subject's conclusions are void when object holds | nothing | nowhere |
| `dominates_error_of` | subject contributes more error than object | nothing | nowhere |
| `displaces_ranking_more_than` | subject reorders the shortlist more than object | nothing | nowhere |

The two columns agree for twelve of the thirteen. The other one is `shares_approximation_with`: a change to one method
does not mean that the other has to be computed again, but a refuted assumption is refuted for both.

"Nothing" and "nowhere" are answers, and that is why the lists are closed. In an ontology (a formal list of terms with
rules between them) a missing rule means "not known", and five of the thirteen predicates would say nothing. Here
`supersedes` says that a replacement does not inherit the doubts about what it replaced, because being wrong is
usually why that was replaced.

### 7 node kinds

What a thing in the belief graph can be. Nothing depends on the kind. The list is closed so that a typing error is
refused.

| kind | |
|---|---|
| `method` | something that computes a number |
| `reference` | something a method is judged against |
| `parameter` | a chosen value the numbers depend on |
| `condition` | a state of the world the numbers assume |
| `quantity` | a physical quantity, however it is obtained |
| `representation` | a way of encoding the object of study |
| `strategy` | a plan for spending a budget |

---

## The `context.toml` format

One file at the top of your project. To add a dataset, relate two columns or describe the project for a catalogue, you
edit this file and nothing else.

### A minimal complete example

Copy this, put a CSV with the columns `energy`, `affinity` and `series_id` at `data/measurements.csv`, and
`python -m claimcheck.relate .` works.

```toml
[project]
name = "my_project"
title = "What this dataset is, in one line"

[[datasets]]
id = "meas"
origin = "computed"                    # a rule in this workflow made it
files = ["data/measurements.csv"]

[[variables]]
dataset = "meas"
name = "energy"
unit = "kcal/mol"                      # UDUNITS-2. Omit only if nobody has declared one
description = "Computed interaction energy"

[[variables]]
dataset = "meas"
name = "affinity"
unit = "1"                             # "1" is dimensionless, declared. Not the same as absent
description = "Measured affinity as pKD"

[[relationships]]
id = "C1"                              # without an id, nobody is warned when the claim is edited
x = "meas.energy"
y = "meas.affinity"
kind = "correlation"
method = "pearson"
claimed = -0.5                         # the number SOMEBODY ASSERTED
resampling_unit = "series_id"          # the column your rows are independent across
[relationships.evidence]
source = "Figure 3 of the paper this pipeline is based on"
locator = "doi:10.0000/example#fig3"
extracted_by = "human"
```

### `[project]`

| key | required | used by | |
|---|---|---|---|
| `name` | yes | everything | the name of the project, in every document it writes |
| `title` | no | croissant, dcat, psdi, rocrate | one line saying what the dataset is |
| `context` | no | croissant, dcat, psdi, rocrate | a longer text: what a reader must know before believing any of it |
| `license` | no | croissant, dcat, psdi, rocrate | a URL, or a short name from SPDX such as `CC-BY-4.0`, which dcat and psdi turn into its address there. They know one by its version, or if it is `MIT`; RO-Crate 1.1 requires it to validate |
| `version` | no | croissant, dcat, psdi | |
| `date_published` | no | croissant, dcat, psdi, rocrate | `YYYY-MM-DD` |
| `citation` | no | croissant | |
| `keywords` | no | dcat, psdi | a list of strings; a PSDI record must have at least one |
| `publisher` | no | dcat, psdi | a name |
| `results` | no | grading | the name of the results directory, by default `results` |
| `figstyle` | no | figures | the matplotlib `.mplstyle` file for the claim figures, see [`figures`](#figures) |

### `[[datasets]]`

One block per dataset.

| key | required | |
|---|---|---|
| `id` | yes | the first half of `id.column` everywhere else |
| `origin` | yes | `"computed"` or `"manual"`, with no default |
| `files` | yes | a list of CSV paths relative to the project root |
| `source` | manual only | where the file came from |
| `retrieved` | manual only | when |
| `sha256` | manual only | checked on every load; the run stops if it does not match |
| `resampling_unit` | recommended | the column that says which rows belong together, for every claim whose `x` is in this dataset; without one each row counts as independent |
| `level` | no | what the data are: `"toy"`, `"test_case"`, `"reference"` or `"real"`, for every claim that does not say so itself |
| `title` | no | what one row is, in one line; it goes into the Croissant file |

### `[[variables]]`

One block per column that a claim uses or that you want to describe. A column without one stays out of the
descriptions.

| key | required | |
|---|---|---|
| `dataset` | yes | which dataset's column this is |
| `name` | yes | the column header |
| `unit` | for a claim | in UDUNITS-2 spelling. A claim that touches a column with no declared unit is `unverifiable` |
| `description` | no | what the column means |

### `[[relationships]]`

One block per claim to check.

| key | required | |
|---|---|---|
| `x`, `y` | yes | `dataset.column`. A bare column name is allowed only when the project has exactly one dataset. For a method that reads one column, write the same column twice |
| `kind` | yes | `"correlation"` or `"value"`: see [methods](#methods) |
| `method` | yes | one of the [methods](#methods), and the declared one is the one that runs |
| `claimed` | this or `claimed_range` | the value somebody asserted |
| `claimed_range` | this or `claimed` | `[lo, hi]`, with `-inf` or `inf` for an open side. The claim agrees when the whole interval lies inside the range, is refuted when all of it lies outside, and is `unverifiable` when it crosses a bound |
| `id` | no | the claim's name in the output and in the names of its figures. No two claims may have the same one. Without one the claim has no line in `verdicts.jsonl`, so an edit gets no `changed_claim` warning |
| `level` | no | what the data are, instead of the dataset's `level`. The verdicts are counted for each level |
| `join` | when `x` and `y` are in different datasets | a column in both that identifies a row; duplicates are refused. The column read as `y` (or `baseline`) must not also be a column of `x`'s dataset |
| `resampling_unit` | recommended | overrides the dataset's |
| `max_ci_width` | no | for `claimed`: with an interval wider than this the claim cannot agree. By default half of what the statistic can span, and no limit for a value in your unit |
| `n_perm` | no | permutation draws for this claim's p; default `2000`, so the smallest p is 1/2001. See [multiplicity](#multiplicity-families-of-claims) |
| `family` | no | the name of a family of claims adjusted together: Holm and maxT p values on each member, never a change of verdict |
| `claimed_family_alpha` | no | the level for the whole family; gives each member a separate `family_verdict`. All members must agree on it |
| `family_method` | no | `"holm"` (default) or `"maxT"`: which adjusted p the family verdict reads |
| `figure` | no | a figure of your own for this claim. With `--require-figures`, `relate` says when the file is not there |
| `plot`, `group_labels` | no | the kind of [claim figure](#figures), and the names of the two groups in it. A kind that the claim has no data for is ignored: `group_summary` needs exactly two values of `x`, and `roc_single` and `bedroc_single` need an estimate |

You can add keys of your own to a claim. `python -m claimcheck.validate .` warns when one is nearly a key that
`relate` reads (`max_ci_widht`).

`[relationships.evidence]` is a table in which you can write what you like. The keys `source`, `locator` and
`extracted_by` go into the published documents.

#### Methods

| `method` | `kind` | `x` and `y` | keys of its own |
|---|---|---|---|
| `pearson` | correlation | two columns | |
| `spearman`, `kendall` (tau-b) | correlation | two columns | `tie_tol`: values this close count as equal |
| [`roc_auc`](roc_auc.md) | correlation | `x` a 0/1 label, `y` a score that is higher for the positives | |
| [`bedroc`](bedroc.md) | correlation | the same | `alpha` (required): the weight of the top of the list |
| [`roc_auc_difference`](roc_auc_difference.md) | correlation | the same | `baseline` (required): the column that `y` is compared with, in the same dataset |
| [`bedroc_difference`](bedroc_difference.md) | correlation | the same | `baseline` and `alpha` (both required) |
| `pearson_difference`, `spearman_difference`, `mae_difference` | correlation | `x` the measured column, `y` a prediction | `baseline` (required); `tie_tol` for `spearman_difference` |
| `mean`, `median`, `sd` | value | one column | |
| `fraction` | value | one 0/1 column: the share of ones | |
| `sign_test` | value | one column, 0/1 or signed: the share of units that count as yes | `event`: `"true"` or `"positive"` |
| [`binomial_count`](binomial_count.md) | value | one 0/1 column with one row per unit | `p_null`: the share under chance, by default `claimed`, or 0.5 when that is not between 0 and 1 |
| `mean_diff` | value | `x` a 0/1 group, `y` a number | |
| `var_share` | value | the variance of `y` divided by that of `x` | |
| `precision`, `recall`, `f1` | value | `x` the prediction, `y` the truth, both 0/1. The result also has the four counts, `specificity` and `fpr` | |
| [`topn_recovery`](topn_recovery.md) | value | `x` the label, `y` 1 for a row in the shortlist | |
| [`pooled_sd`, `pooled_se`](pooled_sd.md) | value | one column of replicates | `group` (required): the column that names what was repeated; `protocol`, `interval`, `pool_check`, and `replicate_mean` for `pooled_se` |
| [`pool_check`](pooled_sd.md) | value | one column of replicates, `claimed = 1` | `group` (required), `protocol` |
| `stratified_dF` | value | `x` 0/1 for the state of a frame, `y` in another dataset, the difference between the two states | `kT` (required), `y_resampling_unit`, `offset` |

In a 0/1 column, 0.5 and more counts as 1. `mean_diff`, `binomial_count` and `topn_recovery` refuse a number other
than 0 and 1, and `stratified_dF` takes it as a frame in neither state. `fraction` says in the verdict line how many
of its values were neither 0 nor 1.

### `[belief]` (optional)

It has three parts, and a file whose parts do not fit together is refused: a claim that names an undeclared node, the
same claim twice, a `rests_on` entry that is empty or names an unknown node.

This is part of `examples/energy_vs_affinity/context.toml`, with more comments and one `note` added. Every node that a
claim mentions must have its own `[[belief.nodes]]` block, and the ones left out here do.

```toml
[belief.rests_on]
# a name you will ask about later -> the node(s) it rests on.
# A dataset id, a rule name or an output path all work. A list is allowed and is
# usually right — a workflow rule exercises several things at once.
energies = "energy"
affinity = "measured_affinity"

[[belief.nodes]]
id = "energy"
kind = "quantity"                      # one of the 7 node kinds
label = "The made-up interaction energy of the docked pose"

# A claim whose status is RECOMPUTED. `tested_by` names a relationship by its id or as
# "x ~ y", and the verdict sets the status. Writing `status` or `evidence` beside
# `tested_by` is refused.
[[belief.claims]]
subject = "energy"
predicate = "approximates"
object = "interaction_strength"
tested_by = "energies.e_int_kcal ~ energies.n_lig_atoms"

# A claim somebody asserts by hand. `status` is required, and statuses in the
# "evidence required" column may not have it empty.
[[belief.claims]]
subject = "docked_pose"
predicate = "approximates"
object = "crystal_pose"
status = "assumed"
note = "a nearby fact that is NOT evidence — it travels with the warning, never as the warrant"
```

### `[jobs]` (optional)

```toml
[jobs]
records = "jobs.jsonl"                 # one JSON object per line
agent = "example-cluster"              # used where a record names no agent
```

The fields of a record are `id` and `question` (both required), `expected` (list), `check`, `verdict` (`agrees` /
`refuted` / `unverifiable`), `generated` (list), `started`, `ended`, `agent`, `superseded_by`, `note`.

### `[psdi]` (optional)

Fields that only a catalogue needs, in the form that PSDI's rules ask for: `landing_page`, `landing_page_label`,
`access_rights` (one of `open`, `restricted`, `embargoed`, `metadata only`, or a COAR URL), `publisher_url`,
`contact_point` (an email address, not a `mailto:` URL), `contact_url`, and `creators` (a list of `{orcid, name}`).
What you leave out stays out of the record. `contact_name` without `contact_url` raises `UndeclarableValue`: PSDI's
contact card has room for an email address and a URL only, and you would never learn that the name went nowhere.

---

## Installation

Python 3.11 or newer, on Linux or macOS. Snakemake, which runs the workflow, needs a C compiler on Python 3.14 and
newer. On Windows, use it inside [WSL](https://learn.microsoft.com/windows/wsl/install). It is not on PyPI, where the
name `claimcheck` belongs to a different project. pip calls this one `pyclaimcheck`, and in Python it is
`import claimcheck`. In a checkout:

```bash
pip install -e .                   # the core. NO dependencies at all
pip install -e ".[graph]"          # + rdflib
pip install -e ".[psdi]"           # + rdflib, pyshacl
pip install -e ".[rocrate]"        # + rocrate, roc-validator
pip install -e ".[conform]"        # all of the above + mlcroissant
pip install -e ".[figures]"        # + matplotlib
pip install -e ".[dev]"            # everything, plus snakemake and the test tools
```

Without one, `pip install git+https://github.com/BenCree/claimcheck` installs the core, and an extra is named like
this: `pip install "pyclaimcheck[graph] @ git+https://github.com/BenCree/claimcheck"`. If pip lists a `claimcheck` too,
run `pip uninstall claimcheck pyclaimcheck` and install again, because both put their files into the same folder. Do
the same for a newer version: pip keeps a package as long as its version number is the same.

| what you want | extra | packages |
|---|---|---|
| check claims, publish Croissant, belief, the jobs report, grading, scaffold | *none* | none |
| `graph`, `dcat`, `evi`, and `jobs` as PROV-O | `graph` | `rdflib>=7.0` |
| the PSDI record and its conformance report | `psdi` | `rdflib>=7.0`, `pyshacl>=0.25` |
| RO-Crate | `rocrate` | `rocrate>=0.13`, `roc-validator>=0.11` |
| `conform` sweeping every format | `conform` | the above + `mlcroissant>=1.1` |
| one figure per claim | `figures` | `matplotlib>=3.7` |
| the example workflow and the test suite | `dev` | the above + `snakemake>=9`, `pytest>=8`, `pytest-xdist>=3.5`, `ruff>=0.17,<0.18`, `mypy>=1.18` |

The install also brings the command `claimcheck <project-dir>`, which is `python -m claimcheck.relate`: it checks the
claims.

The core has no dependencies, and a test checks that. A claim has to be checked where the data are, and a checker that
needs a dozen packages does not get run on a cluster node.

Snakemake is a command that you run and never something that `claimcheck` imports. It reads the JSON files that
Snakemake leaves in `.snakemake/`.
