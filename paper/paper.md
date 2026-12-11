---
title: 'Claimcheck: Zero-Dependency Three-Valued Statistical Claim Adjudication, Snakemake Provenance Verification, and FAIR Dataset Readback'
tags:
  - Python
  - reproducibility
  - provenance
  - confidence intervals
  - Snakemake
  - FAIR metadata
authors:
  - name: Ben Cree
    affiliation: "1"
affiliations:
  - name: Center for Computational Science, RIKEN, Japan
    index: "1"
date: "11 December 2026"
bibliography: paper.bib
---

# Summary

Scientific tables and prose claims drift apart without declared units, cluster-resampled intervals, and verifiable provenance [@wilson2017good; @grossfield2019uncertainty]. We present `claimcheck` (version 0.1.0, MIT license), an open-source Python package for statistical claim adjudication. From declared tables, `claimcheck` recomputes pre-registered hypotheses and returns `agrees`, `refuted`, or `unverifiable`. Core adjudication, belief graphs, Snakemake provenance grading, and phosphor HTML dashboards (`claimcheck-dashboard`) require zero external packages. We verify standard-library isolation behind an import blocker across 14 of 14 cases (exact 95% CI 0.768 to 1, p = 0.000122; agrees) against 0.6 to 1.

# Statement of need

Computational chemistry, structural biology, and machine-learning benchmarks group rows by protein target, scaffold, or seed [@hesterberg2015what; @truchon2007evaluating]. Naive row-level intervals understate uncertainty, and point tolerances misclassify underpowered cohorts as null findings. Exported metadata manifests can also pass schema validation while yielding 0 records to readers [@wilkinson2016fair; @akhtar2024croissant]. Laboratories and automated workflows need a portable verifier that runs wherever Python >= 3.11 is installed. That verifier must refuse ill-posed claims, propagate falsification caveats, and audit Snakemake output provenance [@molder2021snakemake].

# State of the field

Existing packages solve distinct pieces of this workflow (Table 1). Dataframe schema tools such as `pandera` [@pandera2020bantilan] check column types and bounds without cluster-resampled hypothesis adjudication. Workflow runners such as `Snakemake` [@molder2021snakemake] record input SHA-256 checksums and shell commands without statistical verdicts or belief propagation [@clark2014evidence]. Metadata libraries (`mlcroissant` [@akhtar2024croissant], `ro-crate-py` [@soilandreyes2022rocrate], `pySHACL` [@knublauch2017shacl; @albertoni2024dcat3]) build or validate descriptors without recomputed claim ledgers. Rather than reimplementing `Snakemake` or `rdflib`, `claimcheck` decodes `.snakemake/metadata/` directly and layers optional FAIR emitters over its core.

| Package | Core deps | Cluster CI verdict | Multiplicity & belief | Snakemake audit | FAIR & SHACL readback |
|---|---|---|---|---|---|
| `pandera` | pandas | Schema bounds | None | None | None |
| `Snakemake` | Python stack | None | None | Writes store | Workflow crate |
| `mlcroissant` | absl, etils | None | None | None | Croissant loader |
| `ro-crate-py` | rocrate | None | None | None | RO-Crate builder |
| `pySHACL` | rdflib | None | None | None | SHACL validator |
| `claimcheck` | Stdlib (0) | agrees / refuted / unverifiable | Holm, `maxT`, belief | 5-tier grader | Croissant, PSDI, RO-Crate |

# Software design and mathematics

In `context.toml` (Figure 1), each project declares `[project]` metadata, `[[datasets]]`, UDUNITS-2 `[[variables]]`, and `[[relationships]]`. Pre-adjudication `claimcheck.validate` checks every column and `resampling_unit` against CSV headers.

Given $G$ independent clusters, `claimcheck.relate` draws $B =$ 2,000 deterministic cluster resamples (seed 20260815) for 95% intervals $[\hat{\theta}_{\mathrm{lo}}, \hat{\theta}_{\mathrm{hi}}]$. A claimed value $\theta_c$ (or range $[L, U]$) returns `agrees` when enclosed within width $w_{\max}$ (default 1.0). Claims outside the interval return `refuted`. Cohorts with $G <$ 3, width above $w_{\max}$, or boundary-straddling intervals return `unverifiable`. Rank and curve estimators cover `pearson`, `spearman`, `kendall`, `roc_auc`, `bedroc` [@truchon2007evaluating], and paired differences (`roc_auc_difference`, `bedroc_difference`, `mae_difference`). Value estimators cover `mean`, `mean_diff`, `sign_test`, Clopper-Pearson `binomial_count` and `topn_recovery` [@clopper1934use], and `pooled_sd` with `pool_check`. Binary retrieval estimators (`f1`, `precision`, `recall`) emit exact confusion counts (`tp`, `fp`, `fn`, `tn`).

Claims sharing `family = "<name>"` receive Holm step-down [@holm1979simple] and joint-permutation Westfall-Young `maxT` adjusted p values [@westfall1993resampling]. Closed-vocabulary `claimcheck.belief` (7 statuses, 13 predicates) routes refutation caveats across dependency edges while halting at `supersedes`. Optional emitters publish Croissant 1.1, DCAT, SHACL-checked PSDI DCAT, RDF `graph.ttl`, EVI axioms, and RO-Crate 1.1. Shared Snakemake rules build self-contained phosphor-terminal HTML dashboards (`results/dashboard.html`) with SVG intervals, `--serve` streaming, and `--multi` campaign indices.

![Figure 1: **Zero-dependency architecture, provenance verification, and FAIR publishing pipeline of Claimcheck.** Conceptual software architecture connecting `context.toml` claim pre-registration and column validation (`validate.py`), pure-stdlib cluster-resampled adjudication and multiplicity adjustment (`relate.py`, `scrutiny.py`), closed-vocabulary belief caveat propagation (`belief.py`), Snakemake store provenance grading (`grading.py`), default phosphor-terminal HTML dashboards (`dashboard.py`, `propose.py`, `mcp_server.py`), and reader-verified metadata emission (`croissant.py`, `dcat.py`, `psdi.py`, `graph.py`, `rocrate.py`). Solid boxes denote shipped modules; no empirical points or error bars are plotted.](figures/F1.png)

# Empirical validation

Every measurement below arrives at build time from adjudicated `results/claims.json` files without manual transcription.

Across controlled cluster-resampling scenarios, `claimcheck` recovers theoretical verdicts on 12 of 12 cases (exact 95% CI 0.735 to 1, p = 0.000488; agrees) against 0.6 to 1. Across 40 clusters (Figure 2), all 4 null features in `null_screen` stay unrejected under `maxT` at alpha 0.05. Beside that null family, planted monotone signal reaches 0.936 (95% CI 0.865 to 0.966, 40 clusters, p = 0.0005, R² = 0.876; agrees) against 0.55 to 0.99. On 60 compounds, shortlist `f1` reaches 0.774 (95% CI 0.583 to 0.923, 60 compounds; agrees) against 0.5 to 0.98 (12 true positives, 3 false positives, 4 false negatives, 41 true negatives). A seeded random shortlist control scores 0.194 (95% CI 0 to 0.387, 60 compounds; agrees) against 0 to 0.55.

Checking plain DCAT against vendored PSDI SHACL shapes (Figure 3) exposes 23 of 23 records. Dedicated `claimcheck.psdi` emission resolves 23 of 23 records (exact 95% CI 0.852 to 1, p = 2.38e-07; agrees) against 0.75 to 1. Malformed metadata twins score 0 of 8 records (exact 95% CI 0 to 0.369, p = 0.00781; agrees) accepted against 0 to 0.5. Two-sided provenance and scrutiny checks detect 10 of 10 fixtures (exact 95% CI 0.692 to 1, p = 0.00195; agrees) against 0.6 to 1. Clean workflows and default dashboards trigger 0 of 8 fixtures (exact 95% CI 0 to 0.369, p = 0.00781; agrees) false flags against 0 to 0.5.

On mammalian cryptochromes CRY1 and CRY2 [@miller2020isoform; @miller2021structural; @miller2022cry2], `claimcheck` refutes rigid `FFQQFFHC` lid homology between 7D0M and 7D0N at 1.77 Å (95% CI 1.16 to 2.31, 25 sites; refuted) against 0 Å. Lid side-chain rearrangement reaches 3.72 Å (95% CI 1.85 to 5.8, 25 sites; agrees) against 1.5 to 10 Å, and belief propagation routes the caveat solely to `rigid_homology_docking_shortlist`. Selective co-crystals partition by Trp `W399` and `W417` `chi2` sign across 9 of 9 PDB structures (exact 95% CI 0.664 to 1, p = 0.00391; agrees) against 0.6 to 1. Paired `roc_auc_difference` confirms `xlogp` beats heavy-atom count for sub-200 nM ChEMBL4257306 enrichment by 0.15 (95% CI 0.0678 to 0.247, 38 clusters, p = 0.0005; agrees) against -0.35 to 0.35.

![Figure 2: **Family-wise multiplicity control and two-column binary retrieval confusion-matrix adjudication.** Panel a: Spearman correlations across 40 clusters (`data/multiplicity_family.csv`, 2,000 shared cluster permutations). Blue circles mark the 4 null descriptors in `null_screen` (all agrees against 0, dashed zero line); the teal square marks the planted monotone signal (0.936 against 0.55 to 0.99, agrees); vertical bars show 95% cluster-bootstrap intervals. Panel b: binary retrieval across 60 compounds (`data/retrieval_shortlist.csv`, 12 true positives, 3 false positives, 4 false negatives, 41 true negatives): blue circles show `f1` (0.774 against 0.5 to 0.98, agrees), `precision`, and `recall` (0.75 against 0.45 to 0.98, agrees); teal square oracle (1 against 0.99 to 1, agrees); vermilion triangle random control (0.194 against 0 to 0.55, agrees).](figures/F2.png)

![Figure 3: **Zero-dependency core execution, PSDI-SHACL conformance, and two-sided Snakemake provenance verification.** Panel a: binomial proportions and exact 95% Clopper-Pearson intervals across stdlib-only core execution (14 of 14 cases against 0.6 to 1, agrees), three-valued interval calibration (12 of 12 cases against 0.6 to 1, agrees), resolution of plain-DCAT PSDI-SHACL violations (23 of 23 records against 0.75 to 1, agrees), published format readback (7 of 8 records against 0.5 to 1, unverifiable), and malformed twin acceptance (0 of 8 records against 0 to 0.5, agrees). Panel b: two-sided Snakemake provenance, column validation, scrutiny, and default dashboard checks showing planted defect detection (10 of 10 fixtures against 0.6 to 1, agrees) beside clean workflow false flags (0 of 8 fixtures against 0 to 0.5, agrees).](figures/F3.png)

# AI usage disclosure

Agentic AI coding assistants contributed to workflow automation, unit testing, and ASD-STE100 manuscript templating under human scientific direction. Every numerical claim, confidence interval, and verdict is recomputed and verified deterministically via Snakemake and Claimcheck (`results/claims.json`).

# References
