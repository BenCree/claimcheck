# claimcheck tutorials

Interactive standalone and Jupyter tutorials modeled after [TeachOpenCADD](https://github.com/volkamerlab/teachopencadd). Each tutorial is a self-contained `claimcheck` experiment with pre-registered numerical claims in `context.toml`, pure standard-library data scripts, and reproducible verdicts (`agrees`, `refuted`, or `unverifiable`).

| ID | Directory | Dataset | What it covers |
|---|---|---|---|
| T001 | [`T001_loaded_dice_and_claims`](T001_loaded_dice_and_claims/README.md) | 10-dice black-box lab (max 3/roll, 2 surfaces) | Pre-registered claims (`mean`, `mean_diff`, `pool_check`, `fraction`, `sign_test`, `binomial_count`, `pooled_sd`, `pearson`), controls, known answers, pilot vs powered sample sizes, shared session variance cancellation, bootstrap vs Clopper-Pearson vs chi-square CIs |
| T002 | [`T002_moonshot_screening_and_paired_ci`](T002_moonshot_screening_and_paired_ci/tutorial.ipynb) | COVID Moonshot Mpro (`tutorials/data/covid_moonshot_activity_data.csv`) | Virtual screening (`roc_auc`, `bedroc`, `topn_recovery`), heavy-atom baseline, random control, and paired differences (`roc_auc_difference`, `bedroc_difference`) on identical rows |
| T003 | [`T003_moonshot_replicates_and_uncertainty`](T003_moonshot_replicates_and_uncertainty/tutorial.ipynb) | COVID Moonshot Mpro (Fluorescence vs RapidFire) | Orthogonal assay concordance (`spearman`, `kendall`), directional offset (`sign_test`), within-series variance (`pooled_sd`, `pool_check`), and covalent vs non-covalent `mean_diff` |
| T004 | [`T004_moonshot_provenance_and_belief`](T004_moonshot_provenance_and_belief/tutorial.ipynb) | COVID Moonshot Mpro triage table | FAIR publishing (`results/croissant.json`, `results/dcat.ttl`, `results/graph.ttl`), belief propagation (`results/belief.json`), `claimcheck.scrutiny`, and `claimcheck.grading` |

## Data provenance

- `tutorials/data/covid_moonshot_activity_data.csv`: downloaded from `https://covid.postera.ai/covid/activity_data.csv` (COVID Moonshot Consortium, CC0 public domain), 2,062 compounds, sha256 `8348aeaba8f952a8df4617b3329e70715405e428e9bd9da932044a0938a1af04`.

## Environment setup (pick Path A or Path B)

### Path A — Recommended: Fast `venv` + `pip` / `uv` (no Mamba required, ~15 seconds)

Requires Python >= 3.11:

```bash
python3 -m venv .venv && \
  source .venv/bin/activate && \
  python --version && \
  pip install -e ".[figures,graph]" snakemake
```

*(Using [`uv`](https://docs.astral.sh/uv/): `uv venv && source .venv/bin/activate && python --version && uv pip install -e ".[figures,graph]" snakemake`)*

### Path B — Conda / Miniforge (`mamba`)

> No `mamba`? Install [Miniforge](https://github.com/conda-forge/miniforge) (note: Ubuntu's apt hint `samba` and GitHub's `state-spaces/mamba` LLM are unrelated!). After installing Miniforge, initialize your shell once with `mamba shell init -s bash && source ~/.bashrc` (or `-s zsh && source ~/.zshrc`) before running `mamba activate`.

```bash
mamba env create -f tutorials/environment.yml && \
  mamba activate claimcheck-tutorials && \
  python --version
```

## Running T001 locally (standalone Python, no Jupyter or Snakemake required)

```bash
cd tutorials/T001_loaded_dice_and_claims && \
  python start_tutorial.py
```

`start_tutorial.py` runs Snakemake when installed (or falls back automatically to `claimcheck`'s pure-Python pipeline), registers the `claimcheck` MCP server locally (`-s local`, with no `.mcp.json` popup conflicts), and serves the live dashboard at `http://127.0.0.1:8765/`. Pass `--reset` anytime to start fresh. See [`T001_loaded_dice_and_claims/README.md`](T001_loaded_dice_and_claims/README.md) for full Claude Code MCP instructions.

## Running in Jupyter

```bash
cd tutorials/T001_loaded_dice_and_claims && \
  snakemake -n all && \
  snakemake -c1 all && \
  jupyter lab tutorial.ipynb
```
