# claimcheck tutorials

Interactive standalone and Jupyter tutorials modeled after [TeachOpenCADD](https://github.com/volkamerlab/teachopencadd). Each tutorial is a self-contained `claimcheck` experiment with pre-registered numerical claims in `context.toml`, pure standard-library data scripts, and reproducible verdicts (`agrees`, `refuted`, or `unverifiable`).

| ID | Directory | Dataset | What it covers |
|---|---|---|---|
| T001 | [`T001_loaded_dice_and_claims`](T001_loaded_dice_and_claims/README.md) | 10-dice black-box lab (max 3/roll, 2 surfaces) | Pre-registered claims (`mean`, `mean_diff`, `pool_check`, `fraction`, `sign_test`, `binomial_count`, `pooled_sd`, `pearson`), controls, known answers, pilot vs powered sample sizes, shared session variance cancellation, bootstrap vs Clopper-Pearson vs chi-square CIs |
| T002 | [`T002_moonshot_screening_and_paired_ci`](T002_moonshot_screening_and_paired_ci/tutorial.ipynb) | COVID Moonshot Mpro (`tutorials/data/covid_moonshot_activity_data.csv`) | Virtual screening (`roc_auc`, `bedroc`, `topn_recovery`), heavy-atom baseline, random control, and paired differences (`roc_auc_difference`, `bedroc_difference`) on identical rows |
| T003 | [`T003_moonshot_replicates_and_uncertainty`](T003_moonshot_replicates_and_uncertainty/tutorial.ipynb) | COVID Moonshot Mpro (Fluorescence vs RapidFire) | Orthogonal assay concordance (`spearman`, `kendall`), directional offset (`sign_test`), within-series variance (`pooled_sd`, `pool_check`), and covalent vs non-covalent `mean_diff` |
| T004 | [`T004_moonshot_provenance_and_belief`](T004_moonshot_provenance_and_belief/tutorial.ipynb) | COVID Moonshot Mpro triage table | FAIR publishing (`results/croissant.json`, `results/dcat.ttl`, `results/graph.ttl`), belief propagation (`results/belief.json`), `claimcheck.scrutiny`, and `claimcheck.grading` |
| T005 | [`T005_cryptochrome_isoform_selectivity`](T005_cryptochrome_isoform_selectivity/README.md) | Mammalian cryptochrome `CRY1` vs `CRY2` (`24` RCSB PDB structures, ChEMBL `CHEMBL4257306`, PubChem `AID 1797653` & `AID 1411248`) | Gatekeeper Trp (`W399`/`W417`/`W418`) & lid-loop conformational selectivity (`mean_diff`, `binomial_count`, `sign_test`, `roc_auc_difference`, `spearman`), distance-ruler validation (`scrutiny`), and belief-graph caveat propagation when rigid homology assumptions fail |

## Data provenance

- `tutorials/data/covid_moonshot_activity_data.csv`: downloaded from `https://covid.postera.ai/covid/activity_data.csv` (COVID Moonshot Consortium, CC0 public domain), 2,062 compounds, sha256 `8348aeaba8f952a8df4617b3329e70715405e428e9bd9da932044a0938a1af04`.
- `tutorials/data/cryptochrome_rcsb_chains.csv`: `36` mammalian cryptochrome PHR chains across `24` RCSB PDB structures (`14` mouse `Cry1` `P97784` entries + `10` mouse `Cry2` `Q9R194` entries) with atomic gatekeeper `Trp` rotamer states (`out`, `in`, `auxiliary_pocket`, `disordered_truncated`), $\chi_1$/$\chi_2$ torsions, ligand heavy-atom counts, and global $\mathrm{C}_\alpha$ RMSD to `7D0M`, sha256 `5fb963a759c457a6264dcabb1877bbc0cb1a4f9aff1c350fbbbde01a56cde3e9`.
- `tutorials/data/cryptochrome_pocket_vs_lid_7d0m_7d0n.csv`: `25` aligned FAD-binding pocket (`17` aa) and lid-loop (`8` aa) residues comparing unrestrained mouse `CRY1` (`7D0M`) vs mouse `CRY2` (`7D0N`) with `P97784`/`Q16526`/`Q9R194`/`Q49AN0` numbering, $\mathrm{C}_\alpha$ displacements, and side-chain RMSDs, sha256 `ff081486b848f41168276d55d6899fa0a4aa3efb40d33db65af8dbac6bfe5fa7`.
- `tutorials/data/cryptochrome_chembl4257306_sar.csv`: `247` human `Per2-dLuc` circadian clock modulators from ChEMBL `CHEMBL4257306` / PubChem `AID 1411247` (`CHEMBL4296247` `CRY1`/`CRY2` target) with `pEC50`, chemotype indicators (`is_3_6_difluorocarbazole`, `has_sulfonamide_or_sulfamide`, `has_imidazolidinone_or_urea`), and physicochemical properties (`n_heavy_atoms`, `molecular_weight`, `xlogp`, `tpsa`, `rotatable_bonds`), sha256 `f0d6301661c05a17fa6b5f743782ded5eb22d7a629ed24980da24317c49e6f71`.
- `tutorials/data/cryptochrome_aid1797653_epimers.csv`: `15` matched cyclic-headgroup stereoisomer/epimer pairs across `13` 2D connectivity blocks from ChEMBL `CHEMBL5732988` / PubChem `AID 1797653` (`US10214507-B2`) with paired `EC50` (µM), `pEC50`, and `delta_pec50_at2_minus_at1`, sha256 `551e06078217170444beb427113be8b35236fc06314afd650541bed9c3bedcc4`.
- `tutorials/data/cryptochrome_dual_assay_flag3_vs_per2.csv`: `9` matched compounds assayed in both HEK293 `CRY1-FLAG3` protein stabilization (`CHEMBL4257307` / PubChem `AID 1411248`) and U2OS `Per2-dLuc` circadian period lengthening (`PubChem AID 1411247`), sha256 `74b607d6c86de4013cda45b25dd059309f5c214696c0ae77df3007c8676dfbdd`.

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
