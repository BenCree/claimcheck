# Tutorial 5: telling two forms of a made-up enzyme apart

Everything here is made up: the enzyme, its two forms, the compounds and every number. A short script draws the
data at random around a truth that it states at its top, so you can hold each verdict against what was put in.

The enzyme comes as form 1 and form 2. The lid over their pocket has the same sequence in both. The naive guess is
that it also has the same shape, and that no compound can tell the two apart. The claims test that guess and what a
chemist would ask next.

## What you will learn

- One refuted claim puts a caveat on the result that rests on it, and on no other.
- Rows that belong together count as one when the interval is computed. The ten compounds of a sub-series resemble
  each other, so they tell you less than ten unrelated ones.
- Known answers and random controls check the checker. A known answer has to come out, and a control has nothing to
  find.

## Run it

Set up Python as the [tutorials page](../README.md) says. Then, in this folder:

```bash
snakemake -c1
python -m claimcheck.dashboard . --serve --open
```

The first line makes the data, judges the claims and draws a figure for each. The second shows them in your browser
until you press Ctrl+C. [tutorial.ipynb](tutorial.ipynb) takes the same steps in a notebook. If you do not have
Snakemake, these two lines replace the first one, and `True` means that all went well:

```bash
python scripts/make_data.py
python -c "from claimcheck.workflow import run_pipeline; print(run_pipeline('.')['ok'])"
```

## The 16 claims

| | What `context.toml` claims | Verdict |
|---|---|---|
| S1 | The lid has the same sequence in both forms, so it moves no further than the pocket | refuted, it moves about 2 angstrom further |
| S2 | The side chains of the lid move 1.5 to 10 angstrom further than those of the pocket | agrees |
| S3 | The gatekeeper, a side chain at the door of the pocket, turns by 110 to 175 degrees | agrees |
| S4 | In at least 60 % of the structures, compounds for form 1 turn the gatekeeper out and those for form 2 leave it in | agrees, in 9 of 9 |
| E1 | On at least 65 % of the scaffolds, the right-handed form of a compound beats its mirror image | agrees, on 13 of 13 |
| E2 | It does so by 0.15 to 0.80 log units on average | agrees |
| C1 | Fluorine does not change the potency | agrees |
| C2 | Potency scatters by the same amount in every sub-series | refuted, some scatter far more than others |
| C3 | Pooled over the sub-series, that scatter is 0.30 to 1.20 log units | agrees, but C2 says that one number does not fit all |
| C4 | logP picks out the hits as well as plain size does, give or take 0.35 in AUROC (0.5 is a coin, 1 is perfect) | agrees |
| A1 | The cell assay reads 0.8 to 3 log units higher than the assay on the protein alone | agrees |
| KA1 | Known answer: the backbone shifts with 2 angstrom added average 2.5 to 4.5 angstrom | agrees |
| KA2 | Known answer: potency has a rank correlation of 1 with a copy of itself | agrees |
| KA3 | Known answer: size picks out the hits exactly as well as a copy of itself | agrees |
| CTL1 | Control: the same potencies, dealt out again at random, do not correlate with the real ones | agrees |
| CTL2 | Control: a random score picks out the hits no better than a coin | agrees |

## What the wrong guess costs

Picture two lists of compounds to make next. Here they are only names, and the `[belief]` part of `context.toml` says
what each of them rests on.

- `rigid_homology_docking_shortlist` comes from docking into one rigid model that stands for both forms. That is only
  right if the lid moves no further than the rest of the pocket, which is what S1 claims. The data refute S1: the lid
  sits about 2 angstrom off, so a compound that fits under it in one form can bump into it in the other. This list
  gets a caveat, marked `falsified`.
- `isoform_selective_lead_triage` does not use that model. It picks compounds by the way they turn the gatekeeper (S4),
  takes the right-handed form of each (E1) and tests them in cells, because that assay reads higher (A1). These three
  claims hold, so it gets no caveat.

On the dashboard, look for "Belief Propagation Graph". `results/belief.json` says the same.

## The truth

It stands at the top of [scripts/make_data.py](scripts/make_data.py). Set `LID_EXTRA_SHIFT` to 0 and run again: S1
holds, and the caveat is gone.

Another `SEED` gives other tables with the same truth behind them. C1, CTL1 and CTL2 claim that there is nothing to
see, and chance refutes each of them in 1 draw of 10 to 15. A 95 % interval should miss 1 time in 20, but with only 12
sub-series it comes out a little too narrow. The seed in the script was picked so that none of the three is refuted.
The other 13 verdicts stay.
