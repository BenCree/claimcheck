# Tutorials

Five small projects with claims about data, and with verdicts that you can recompute. Begin with the first, which
needs no chemistry. The form follows [TeachOpenCADD](https://github.com/volkamerlab/teachopencadd).

| | Tutorial | Data | What it covers |
|---|---|---|---|
| T001 | [`T001_loaded_dice_and_claims`](T001_loaded_dice_and_claims/README.md) | Ten simulated dice, on two surfaces | Find the loaded dice, or let an AI assistant find them. How to write claims, controls and known answers, how many rolls are enough, and when data may be pooled |
| T002 | [`T002_moonshot_screening_and_paired_ci`](T002_moonshot_screening_and_paired_ci/tutorial.ipynb) | COVID Moonshot, main protease (Mpro) | Does a score find the active compounds better than their size does? `roc_auc`, `bedroc`, `topn_recovery`, a random control, and `roc_auc_difference` and `bedroc_difference` on the same rows |
| T003 | [`T003_moonshot_replicates_and_uncertainty`](T003_moonshot_replicates_and_uncertainty/tutorial.ipynb) | COVID Moonshot, two assays | Do two assays agree? `spearman`, `kendall`, an offset with `sign_test`, the spread within a series with `pooled_sd` and `pool_check`, and `mean_diff` |
| T004 | [`T004_moonshot_provenance_and_belief`](T004_moonshot_provenance_and_belief/tutorial.ipynb) | COVID Moonshot, one table | Publish data together with its claims (Croissant, DCAT, RDF), pass a refuted assumption on to what rests on it (`[belief]`), and grade the files |
| T005 | [`T005_isoform_selectivity`](T005_isoform_selectivity/README.md) | A made-up enzyme with two forms | How one refuted claim puts a caveat on the result that rests on it, and on no other, with claims about structures and potencies |

## Where the data come from

- `tutorials/data/covid_moonshot_activity_data.csv` is from `https://covid.postera.ai/covid/activity_data.csv` (COVID
  Moonshot Consortium), downloaded by 2026-12-02: 2,062 compounds, sha256
  `8348aeaba8f952a8df4617b3329e70715405e428e9bd9da932044a0938a1af04`. The project states the licence of its data,
  CC0-1.0, in the README of [its repository](https://github.com/postera-ai/COVID_moonshot_submissions).
- Tutorial 5 needs no file in `tutorials/data/`. Its enzyme, compounds and numbers are made up by
  [`make_data.py`](T005_isoform_selectivity/scripts/make_data.py), which also says what truth it planted.

## Install

Either way starts in the top folder of claimcheck: `git clone https://github.com/BenCree/claimcheck && cd claimcheck`.

### With pip

You need Python 3.11 to 3.13 (on a newer one, Snakemake needs a C compiler):

```bash
python3 -m venv .venv && \
  source .venv/bin/activate && \
  python --version && \
  pip install -e ".[figures,graph]" snakemake
```

With [`uv`](https://docs.astral.sh/uv/), write `uv venv` for `python3 -m venv .venv`, and `uv pip install` for
`pip install`.

### With mamba

If you do not have `mamba`, install [Miniforge](https://github.com/conda-forge/miniforge), and run
`mamba shell init -s bash && source ~/.bashrc` once (or `-s zsh && source ~/.zshrc`). Beware of two similar names: the
package `samba`, which Ubuntu suggests, and `state-spaces/mamba` on GitHub, a language model, are something else.

```bash
mamba env create -f tutorials/environment.yml && \
  mamba activate claimcheck-tutorials && \
  python --version
```

## Run the first tutorial

```bash
cd tutorials/T001_loaded_dice_and_claims && \
  python start_tutorial.py
```

`start_tutorial.py` runs Snakemake, or the same steps in Python if it is not installed, and serves the dashboard at
`http://127.0.0.1:8765/`. `--connect-mcp` also connects Claude Code, and `--reset` starts again from nothing.
[Its page](T001_loaded_dice_and_claims/README.md) has the rest.

## Run tutorial 5

Run `snakemake -c1` in `tutorials/T005_isoform_selectivity`. [Its page](T005_isoform_selectivity/README.md) has the
rest.

## Run a tutorial as a notebook

```bash
cd tutorials/T001_loaded_dice_and_claims && \
  snakemake -n all && \
  snakemake -c1 all && \
  jupyter lab tutorial.ipynb
```

The other notebooks open in the same way from their own folders. `mamba` has installed Jupyter for you. With `pip`,
run `pip install jupyterlab` first.
