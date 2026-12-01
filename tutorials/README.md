# claimcheck tutorials

Interactive Jupyter notebook tutorials modeled after [TeachOpenCADD](https://github.com/volkamerlab/teachopencadd). Each tutorial is a self-contained Snakemake + `claimcheck` experiment with pre-registered claims in `context.toml`, pure standard-library data scripts, and executed notebook outputs.

| ID | Directory | Dataset | What it covers |
|---|---|---|---|
| T001 | [`T001_loaded_dice_and_claims`](T001_loaded_dice_and_claims/tutorial.ipynb) | Synthetic 4-dice experiment (3 fair, 1 loaded) | Pre-registered claims (`mean`, `mean_diff`, `fraction`, `sign_test`, `binomial_count`, `pooled_sd`, `pearson`), controls, known answers, sample size effects, bootstrap vs Clopper-Pearson vs chi-square CIs |
| T002 | [`T002_moonshot_screening_and_paired_ci`](T002_moonshot_screening_and_paired_ci/tutorial.ipynb) | COVID Moonshot Mpro (`tutorials/data/covid_moonshot_activity_data.csv`) | Virtual screening (`roc_auc`, `bedroc`, `topn_recovery`), heavy-atom baseline, random control, and paired differences (`roc_auc_difference`, `bedroc_difference`) on identical rows |
| T003 | [`T003_moonshot_replicates_and_uncertainty`](T003_moonshot_replicates_and_uncertainty/tutorial.ipynb) | COVID Moonshot Mpro (Fluorescence vs RapidFire) | Orthogonal assay concordance (`spearman`, `kendall`), directional offset (`sign_test`), within-series variance (`pooled_sd`, `pool_check`), and covalent vs non-covalent `mean_diff` |
| T004 | [`T004_moonshot_provenance_and_belief`](T004_moonshot_provenance_and_belief/tutorial.ipynb) | COVID Moonshot Mpro triage table | FAIR publishing (`results/croissant.json`, `results/dcat.ttl`, `results/graph.ttl`), belief propagation (`results/belief.json`), `claimcheck.scrutiny`, and `claimcheck.grading` |

## Data provenance

- `tutorials/data/covid_moonshot_activity_data.csv`: downloaded from `https://covid.postera.ai/covid/activity_data.csv` (COVID Moonshot Consortium, CC0 public domain), 2,062 compounds, sha256 `8348aeaba8f952a8df4617b3329e70715405e428e9bd9da932044a0938a1af04`.

## Environment setup

```bash
mamba env create -f tutorials/environment.yml
mamba activate claimcheck-tutorials
```

## Running locally (standalone Python, no Jupyter required)

```bash
cd tutorials/T001_loaded_dice_and_claims
python start_tutorial.py   # initializes Snakemake, prints Claude MCP setup, and serves http://127.0.0.1:8765/
```

See [`T001_loaded_dice_and_claims/README.md`](T001_loaded_dice_and_claims/README.md) for full step-by-step Claude MCP and Anthropic API instructions.

## Running in Jupyter

```bash
cd tutorials/T001_loaded_dice_and_claims
snakemake -n all
snakemake -c1 all      # writes results/dashboard.html (one figure per claim) and opens it when a display is present
jupyter lab tutorial.ipynb
```
