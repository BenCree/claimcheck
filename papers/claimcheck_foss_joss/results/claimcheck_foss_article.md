# Claimcheck: Zero-Dependency Three-Valued Statistical Claim Adjudication, Snakemake Provenance Verification, FAIR Metadata Readback, and Phosphor-Terminal Dashboards

*Open-source software manuscript (Draft v1, 11 December 2026). Package version 0.1.0 (MIT license, repository https://github.com/BenCree/claimcheck). Written in ASD-STE100 Simple Technical English. Every printed measurement, confidence interval, unit count, p value, R squared, confusion count, and verdict arrives at build time from live adjudicated Claimcheck results/claims.json ledgers. Every software version and protocol constant arrives from config/constants.toml with its source path.*

## Abstract

Computational studies routinely publish numerical claims that become detached from their units, resampling structure, and execution recipes. We present *Claimcheck*, an MIT-licensed Python package that recomputes pre-registered statistical claims from declared tables and returns agrees, refuted, or unverifiable. Core adjudication, belief propagation, provenance checks, and HTML dashboards run without third-party dependencies across 14 of 14 cases (0.6 to 1, agrees).

Across controlled cluster-resampled benchmarks, *Claimcheck* recovers exact theoretical verdicts on 12 of 12 cases (0.6 to 1, agrees). Shared-stream cluster permutations provide Holm and Westfall-Young *maxT* family adjustments while recovering planted monotone signal at 0.936 (0.55 to 0.99, agrees). Binary shortlist retrieval reports exact confusion counts (12 true positives, 3 false positives, 4 false negatives, 41 true negatives) at F1 0.774 (0.5 to 0.98, agrees).

Checking plain DCAT against vendored PSDI SHACL shapes exposes 23 of 23 records that *claimcheck.psdi* resolves (0.75 to 1, agrees). Malformed metadata twins score 0 of 8 records (0 to 0.5, agrees). Two-sided Snakemake provenance and scrutiny audits detect 10 of 10 fixtures (0.6 to 1, agrees) with 0 of 8 fixtures false flags (0 to 0.5, agrees). On cryptochromes CRY1 and CRY2, *Claimcheck* refutes rigid lid homology (1.77 Å vs 0 Å, refuted) and confirms rotamer partitioning across 9 of 9 PDB structures (0.6 to 1, agrees).

## Introduction

Scientific tables and the claims written about them separate rapidly during iterative computational campaigns (Wilson et al. 2017; Grossfield et al. 2019). A correlation or error reduction quoted in a report depends on physical units, join coverage, outlier handling, and the independent unit of resampling (Hesterberg 2015; Truchon and Bayly 2007). When rows share protein targets, chemical scaffolds, or simulation seeds, naive row-level intervals understate uncertainty and convert noise into apparent discoveries (Grossfield et al. 2019).

Manual transcription and automated text generation compound this fragility. Copy-pasted point estimates survive input updates, and underpowered comparisons get misreported as null effects. Exported metadata manifests also pass syntax checks while yielding 0 records to downstream loaders (Wilkinson et al. 2016; Akhtar et al. 2024). Target users include computational chemists, structural biologists, machine-learning benchmark authors, and automated laboratory workflows on workstations and headless cluster nodes.

Existing open-source packages address separate layers of this problem, as summarised in Table 1. Dataframe validators such as *Pandera* (Bantilan 2020) enforce column types and value bounds without cluster-resampled hypothesis verdicts or unverifiable interval guards. Workflow engines such as *Snakemake* (Mölder et al. 2021) record input SHA-256 checksums and timestamps without linking provenance to statistical verdicts or belief caveats (Clark et al. 2014).

Metadata libraries such as *mlcroissant* (Akhtar et al. 2024), *ro-crate-py* (Soiland-Reyes et al. 2022), and *pySHACL* (Knublauch and Kontokostas 2017; Albertoni et al. 2024) serialize or validate descriptors without recomputed claims or unit checks. Instead of duplicating *Snakemake* or *rdflib*, *Claimcheck* (Fig. 1) pairs a zero-dependency statistical core with Snakemake provenance audits, FAIR emitters, belief graphs, and phosphor HTML dashboards.

## Results

### Zero-dependency core architecture and three-valued interval calibration

The *Claimcheck* core imports only the Python >= 3.11 standard library and classifies pre-registered hypotheses into agrees, refuted, and unverifiable verdicts (Fig. 1, Fig. 3). In *context.toml*, an experiment declares its datasets (*computed* or *manual* with pinned SHA-256 digests), UDUNITS-2 column units, and pre-registered relationships naming an explicit *resampling_unit*. Keeping core adjudication free of external libraries allows identical verification inside minimal containers and cluster batch nodes.

To test zero-dependency portability directly rather than inspecting import lines, we executed each core module behind a Python meta-path hook that blocks every non-standard-library package. All core modules import and pass functional self-checks across 14 of 14 cases (exact 95% CI 0.768 to 1, p = 0.000122; agrees) against 0.6 to 1 (Table 2). Before running estimators, *claimcheck.validate* checks every declared column and resampling unit against CSV headers so typos halt execution immediately.

We next evaluated three-valued statistical classification across controlled synthetic cohorts. Cohorts span true associations, false predictions, underpowered small-cluster cohorts, missing units, and boundary identities. Additional cohorts test paired *roc_auc_difference*, Clopper-Pearson counts (Clopper and Pearson 1934), and heteroscedastic *pool_check* rules. Adjudication recovers the exact theoretical verdict on 12 of 12 cases (exact 95% CI 0.735 to 1, p = 0.000488; agrees) against 0.6 to 1. A seeded random permutation of verdict labels scores 2 of 12 cases (exact 95% CI 0.0209 to 0.484, p = 0.0386; unverifiable) against 0.05 to 0.8 (Table 2). Notably, when every unit in a small cohort passes at 1 yet the Clopper-Pearson interval straddles 0.5, *Claimcheck* returns unverifiable rather than an unearned pass.

### Family-wise multiplicity control and binary retrieval confusion diagnostics

Shared-stream cluster permutations adjust p values across hypothesis families via Holm and Westfall-Young *maxT* procedures, while binary retrieval estimators report exact confusion-matrix counts (Fig. 2). Screening campaigns frequently test multiple descriptors against one biological outcome across clustered compounds. Under *family = "null_screen"*, *claimcheck.relate* shares identical cluster permutations across aligned family members. That shared stream yields Holm step-down adjustments (Holm 1979) and correlation-aware Westfall-Young *maxT* p values (Westfall and Young 1993).

Across 40 clusters (Fig. 2), all 4 collinear and independent null descriptors in *null_screen* remain unrejected at family-wise alpha 0.05. Individual null estimates read 0.205 (95% CI -0.146 to 0.498, 40 clusters, p = 0.2, R² = 0.0422; agrees) against 0, 0.228 (95% CI -0.124 to 0.524, 40 clusters, p = 0.149, R² = 0.0521; agrees) against 0, -0.0274 (95% CI -0.335 to 0.318, 40 clusters, p = 0.878, R² = 0.00075; agrees) against 0, and -0.138 (95% CI -0.418 to 0.173, 40 clusters, p = 0.399, R² = 0.0191; agrees) against 0. Beside the null family, the planted monotone signal recovers rank correlation 0.936 (95% CI 0.865 to 0.966, 40 clusters, p = 0.0005, R² = 0.876; agrees) against 0.55 to 0.99 (Table 2). Family p adjustments travel alongside each row without altering interval-based claim verdicts.

For virtual screening shortlists where rank correlation over inactive decoys obscures early retrieval (Truchon and Bayly 2007), *Claimcheck* provides two-column binary indicators *f1*, *precision*, and *recall*. Every row emits exact confusion counts (*tp*, *fp*, *fn*, *tn*, *precision*, *recall*, *specificity*, and *fpr*). Across 60 compounds (Fig. 2), shortlist selection yields 12 true positives, 3 false positives, 4 false negatives, and 41 true negatives. Adjudicated *f1* reaches 0.774 (95% CI 0.583 to 0.923, 60 compounds; agrees) against 0.5 to 0.98, and *recall* reaches 0.75 (95% CI 0.5 to 0.941, 60 compounds; agrees) against 0.45 to 0.98. Because the upper bootstrap bound of *precision* touches 1 above its strict upper target, *precision* reads 0.8 (95% CI 0.579 to 1, 60 compounds; unverifiable) against 0.5 to 0.99. Self-truth oracle *f1* scores 1 (95% CI 1 to 1, 60 compounds; agrees) against 0.99 to 1, whereas a seeded random shortlist scores 0.194 (95% CI 0 to 0.387, 60 compounds; agrees) against 0 to 0.55 (Table 2).

### PSDI-SHACL conformance and reader-level FAIR metadata readback

Checking plain W3C DCAT against vendored PSDI SHACL shapes exposes structural violations that *claimcheck.psdi* eliminates (Fig. 3). Consumer readback simultaneously catches valid manifests whose files do not resolve. Schema validation alone does not prove that a downstream researcher can load a published dataset (Wilkinson et al. 2016). During our development, a valid Croissant manifest yielded 0 records because relative paths resolved from the metadata subfolder.

To measure external catalogue conformance against rules written by domain maintainers, *Claimcheck* vendors 68 kB of pinned PSDI SHACL shapes (Knublauch and Kontokostas 2017; Albertoni et al. 2024). Checking plain *claimcheck.dcat* output against those shapes produces 23 of 23 records, including closed-shape rejections of custom namespace terms and literal download URLs. Dedicated *claimcheck.psdi* emission resolves 23 of 23 records (exact 95% CI 0.852 to 1, p = 2.38e-07; agrees) against 0.75 to 1, leaving 0 real violations modulo 3 documented absent-identifier exemptions (Table 3).

We next audited multi-format consumer readback (Fig. 3). Croissant record loading (Akhtar et al. 2024), PSDI SHACL, RDF *graph.ttl*, EVI axioms (Clark et al. 2014), RO-Crate 1.1 (Soiland-Reyes et al. 2022), RFC-8259 *null* ranges, and broken-URL refusal all pass. Plain DCAT relative literal dereferencing records the expected root-offset gap, yielding 7 of 8 records (exact 95% CI 0.473 to 0.997, p = 0.0703; unverifiable) against 0.5 to 1. We also tested planted malformed twins with broken URLs, *Infinity* JSON tokens, fake identifiers, closed VCards, and missing licenses. Additional malformed twins carry altered digests, fan-out joins, and *eV*-to-*kcal/mol* unit mismatches. Across those twins, *Claimcheck* accepts 0 of 8 records (exact 95% CI 0 to 0.369, p = 0.00781; agrees) against 0 to 0.5 (Table 3).

### Snakemake provenance grading, scrutiny guards, and default phosphor dashboards

Without writing duplicate run receipts, *claimcheck.grading* decodes Snakemake metadata records to audit file provenance, while *claimcheck.dashboard* builds phosphor-terminal HTML views by default (Fig. 1, Fig. 3). Snakemake already records input SHA-256 digests, rule names, commands, and timestamps in *.snakemake/metadata/* (Mölder et al. 2021). The grader reads that store directly and assigns each artifact to 5 tiers (*NONE*, *DECLARED*, *EXECUTED*, *REPRODUCED*, *VERIFIED*). It also checks whether *results/graph.ttl* brings the experiment into the RDF corpus.

In parallel, *claimcheck.scrutiny* inspects ledgers and Markdown logs for three silent failure modes. These cover bound-pinned *cannot_fail* claims, inverted *refuted_control* baselines, and *prose_conflict* text with mismatched confidence intervals. Planted defect fixtures test unclaimed files, mutated inputs, timestamp edits, interrupted markers, vanished outputs, log tracebacks, missing columns, and all three scrutiny guards. Across those planted defects, *Claimcheck* detects 10 of 10 fixtures (exact 95% CI 0.692 to 1, p = 0.00195; agrees) against 0.6 to 1 (Table 3).

Every run of the shared *check_claims* and *graph* Snakemake rules also writes HTML views (*dashboard.html*) and proposals (*proposals.json*) inside *results/* by default. Built via *claimcheck-dashboard* using only the Python standard library, each phosphor page embeds base64 plots, SVG interval cards, belief graphs, *--serve* streaming, and *--multi* indices. On clean Snakemake workflows, default dashboards, campaign indices, and live HTTP checks, false flags read 0 of 8 fixtures (exact 95% CI 0 to 0.369, p = 0.00781; agrees) against 0 to 0.5 (Table 3).

### Mammalian cryptochrome CRY1 versus CRY2 selectivity and belief propagation

On mammalian cryptochromes CRY1 and CRY2, *Claimcheck* refutes rigid-pocket homology, routes the caveat selectively, and verifies structural and chemical selectivity determinants (Fig. 4, Extended Data Fig. 1). Mammalian CRY1 and CRY2 share 94.1% sequence identity across 17 FAD-pocket sites and 100% identity across 8 *FFQQFFHC* lid sites (Miller et al. 2020; Miller et al. 2021; Miller et al. 2022). Despite that near-complete conservation, small-molecule modulators achieve strong isoform selectivity.

Across superposed apo CRY1 (7D0M) and CRY2 (7D0N) structures (Fig. 4, Extended Data Fig. 1), *Claimcheck* refutes zero C-alpha displacement difference between lid and pocket at 1.77 Å (95% CI 1.16 to 2.31, 25 sites; refuted) against 0 Å. Lid-loop heavy-atom side chains rearrange above the primary pocket by 3.72 Å (95% CI 1.85 to 5.8, 25 sites; agrees) against 1.5 to 10 Å. The rigid +2.0 Å coordinate-translation ruler control recovers 3.34 Å (95% CI 2.98 to 3.72, 25 sites; agrees) against 2.5 to 4.5 Å, satisfying distance-instrument scrutiny (Table 4). Selective co-crystal ligands partition by negative *W399* and positive *W417* *chi2* rotamers across 9 of 9 PDB structures (exact 95% CI 0.664 to 1, p = 0.00391; agrees) against 0.6 to 1.

In the declared *[belief]* graph, refuting *BM_CRY_S1* automatically propagates a *falsified* caveat onto *rigid_homology_docking_shortlist*. Because *conformation_selective_triage* declares a *supersedes* edge over rigid homology and rests on *BM_CRY_S4* (agrees), *isoform_selective_lead_triage* inherits 0 falsified caveats. Across 247 ChEMBL4257306 carbazole modulators (Extended Data Fig. 1), core difluorination mean potency difference across tail clusters reads -0.0306 pEC50 (95% CI -0.27 to 0.178, 38 clusters; agrees) against 0 pEC50. Paired *roc_auc_difference* on identical compounds shows lipophilicity (*xlogp*) beats heavy-atom count for sub-200 nM enrichment by 0.15 (95% CI 0.0678 to 0.247, 38 clusters, p = 0.0005; agrees) against -0.35 to 0.35. Matched cyclic-headgroup epimers favour the *(@@)* stereoisomer across 13 of 13 blocks (95% CI 1 to 1, p = 0.000244; agrees) against 0.65 to 1. Functional *Per2-dLuc* period lengthening exceeds bulk *CRY1-FLAG3* stabilization by 1.73 pEC50 (95% CI 1.14 to 2.3, 9 compounds; agrees) against 0.8 to 3 pEC50. Self-copy rank correlation reaches 1 (95% CI 1 to 1, 38 clusters, p = 0.0005, R² = 1; agrees) against 1, and paired AUROC self-difference reaches 0 (95% CI 0 to 0, 38 clusters, p = 1; agrees) against 0. Shuffled potency control reads 0.0148 (95% CI -0.14 to 0.137, 38 clusters, p = 0.893, R² = 0.000218; agrees) against 0, and uniform random AUROC reads 0.512 (95% CI 0.45 to 0.575, 38 clusters, p = 0.864; agrees) against 0.5 (Table 4).

## Discussion

Our benchmarks clarify three operational boundaries of *Claimcheck*. First, cluster-bootstrap percentile intervals can under-cover nominal levels below 35 clusters (Hesterberg 2015). To guard small cohorts, *Claimcheck* refuses cohorts below 3 clusters as unverifiable and uses exact Clopper-Pearson intervals on *binomial_count* and *topn_recovery*. For *pooled_sd* and *pooled_se*, it defaults to exact chi-square intervals below 35 groups.

Second, as confirmed by our live readback audit (7 of 8 records), plain *claimcheck.dcat* emits project-relative download literals that do not resolve from *results/dcat.ttl* alone. Projects requiring strict external catalogue resolution should emit *claimcheck.croissant* (which rewrites *contentUrl* relative to the output directory), *claimcheck.psdi* (which enforces full IRIs under SHACL), or root-anchored *claimcheck.rocrate*.

Third, Snakemake records input digests rather than output digests, so *claimcheck.grading* detects post-run output edits via modification-time drift exceeding 1.0 s. Detecting edits with reset timestamps requires *claimcheck.grading --reproduce*, which reruns the workflow in an isolated copy and compares SHA-256 digests.

Two extensions build naturally on this architecture. First, wrapping Snakemake input and output digests in cryptographic *in-toto* Dead Simple Signing Envelope (DSSE) attestations will bind verdicts to verifiable runner identities across multi-institution campaigns. Second, pairing automated literature table extraction with *context.toml* scaffolding will verify published statistical claims against their source tables upon ingestion.

## Closing

The *Claimcheck* core executes without third-party dependencies across 14 of 14 cases (0.6 to 1, agrees) and classifies three-valued cluster-resampled verdicts across 12 of 12 cases (0.6 to 1, agrees). Multiplicity-controlled permutation families separate null features from planted signal (0.936 vs 0.55 to 0.99, agrees), and binary shortlist adjudication pairs resampled *f1* (0.774 vs 0.5 to 0.98, agrees) with exact confusion counts. Dedicated PSDI emission resolves 23 of 23 records (0.75 to 1, agrees), and provenance checks detect 10 of 10 fixtures (0.6 to 1, agrees). On mammalian CRY1 and CRY2, *Claimcheck* quantifies lid-loop rearrangement (3.72 Å vs 1.5 to 10 Å, agrees) and selective tryptophan rotamer partitioning across 9 of 9 PDB structures (0.6 to 1, agrees).

## Methods

**Cluster-resampled intervals and three-valued verdicts.** Given observations partitioned into $G$ declared independent units (*resampling_unit*), *claimcheck.relate* draws $B =$ 2,000 cluster-bootstrap resamples seeded deterministically at 20260815. Each draw samples $G$ whole clusters with replacement and recomputes estimator $\hat{\theta}$ across all rows in the drawn clusters. From the bootstrap distribution, *claimcheck.relate* extracts the central 95% percentile interval $[\hat{\theta}_{\mathrm{lo}}, \hat{\theta}_{\mathrm{hi}}]$. A point claim $\theta_c$ (or closed/open range $[L, U]$) returns agrees when $\theta_c \in [\hat{\theta}_{\mathrm{lo}}, \hat{\theta}_{\mathrm{hi}}]$ (or $[\hat{\theta}_{\mathrm{lo}}, \hat{\theta}_{\mathrm{hi}}] \subseteq [L, U]$) and interval width satisfies $\hat{\theta}_{\mathrm{hi}} - \hat{\theta}_{\mathrm{lo}} \le w_{\max}$ (default 1.0). It returns refuted when $\theta_c$ lies outside the interval (or the interval lies disjoint from $[L, U]$), and unverifiable when $G <$ 3, a unit is undeclared, width exceeds $w_{\max}$, or the interval straddles a range boundary.

**Estimators, paired differences, and confusion matrices.** Rank and linear estimators cover *pearson*, *spearman*, and *kendall* ($\tau_b$ with optional *tie_tol*), screening curves *roc_auc* and *bedroc* (Truchon and Bayly 2007), and paired three-column differences (*roc_auc_difference*, *bedroc_difference*, *spearman_difference*, *pearson_difference*, *mae_difference*) computed on identical rows with unit-level column-swap p values (*paired_swap_p*). Value estimators cover *mean*, *sd*, *fraction*, *var_share*, *mean_diff*, *sign_test*, *binomial_count* and *topn_recovery* (exact Clopper-Pearson intervals (Clopper and Pearson 1934)), *pooled_sd* and *pooled_se* (exact chi-square below 35 groups, cluster bootstrap above, beside *pool_check* Hartley $F_{\max}$ and Brown-Forsythe criteria), and two-well *stratified_dF*. Binary retrieval estimators (*f1*, *precision*, *recall*) threshold indicators at 0.5, compute $\mathrm{F}_{\mathrm{score}} = 2\,\mathrm{TP} / (2\,\mathrm{TP} + \mathrm{FP} + \mathrm{FN})$, and attach exact confusion counts (*tp*, *fp*, *fn*, *tn*, *precision*, *recall*, *specificity*, *fpr*).

**Cluster permutations and family-wise multiplicity.** Two-sided cluster permutation p values shuffle outcome values across whole clusters (2,000 draws by default, tie tolerance 1e-12). Claims sharing *family = "<name>"* on aligned cluster orders share one joint permutation stream, yielding Holm step-down adjusted $p_{\mathrm{Holm}}$ (Holm 1979) and Westfall-Young single-step $p_{\mathrm{maxT}} = (1 + \sum_d \mathbb{I}[\max_j |T_j^{(d)} - c_j| \ge |T_k - c_k|]) / (D + 1)$ (Westfall and Young 1993).

**Belief propagation, FAIR readback, and Snakemake provenance.** In *claimcheck.belief*, assertions over a closed vocabulary (7 statuses, 13 predicates, 7 node kinds) link recomputed verdicts (*tested_by*) to delivered artifacts (*rests_on*), halting doubt across *supersedes* edges. Emitters generate Croissant 1.1 (Akhtar et al. 2024), W3C DCAT (Albertoni et al. 2024), SHACL-checked PSDI DCAT (Knublauch and Kontokostas 2017), RDF Turtle (*graph.ttl*), EVI axioms (Clark et al. 2014), and RO-Crate 1.1 (Soiland-Reyes et al. 2022). In *claimcheck.grading*, URL-safe base64 keys under *.snakemake/metadata/* decode input SHA-256 digests, timestamps, logs, and default *results/dashboard.html* / *results/proposals.json* side effects without writing duplicate receipts. We read every result in this document at build time from the claims.json files named in atom_claims.tsv: 30 claims from 1 claims files. Protocol constants live in config/constants.toml with each source path. The verdicts use these digests of claimcheck relate.py: 14410e9f48f4ab4f (claimcheck commit worktree; 1 file). Results/digests.tsv lists each checker and context.toml digest. Results/tokens.tsv lists every printed token and its source. Each rebuild re-reads every claims file and stops if any verdict changes.

## Figure legends

**Fig. 1 | Zero-dependency architecture, provenance verification, and FAIR publishing pipeline of Claimcheck.** Conceptual software architecture connecting `context.toml` claim pre-registration and column validation (`validate.py`), pure-stdlib cluster-resampled adjudication and multiplicity adjustment (`relate.py`, `scrutiny.py`), closed-vocabulary belief caveat propagation (`belief.py`), Snakemake store provenance grading (`grading.py`), default phosphor-terminal HTML dashboards (`dashboard.py`, `propose.py`, `mcp_server.py`), and reader-verified metadata emission (`croissant.py`, `dcat.py`, `psdi.py`, `graph.py`, `rocrate.py`). Solid boxes denote shipped modules; no empirical points or error bars are plotted.

![Fig. 1](results/figs/F1_architecture.png)
<!-- caption sidecar: results/figs/F1_architecture.commentary.md -->

**Fig. 2 | Family-wise multiplicity control and two-column binary retrieval confusion-matrix adjudication.** Panel a: Spearman correlations across 40 clusters (`data/multiplicity_family.csv`, 2,000 shared cluster permutations). Blue circles mark the 4 null descriptors in `null_screen` (all agrees against 0, dashed zero line); the teal square marks the planted monotone signal (0.936 against 0.55 to 0.99, agrees); vertical bars show 95% cluster-bootstrap intervals. Panel b: binary retrieval across 60 compounds (`data/retrieval_shortlist.csv`, 12 true positives, 3 false positives, 4 false negatives, 41 true negatives): blue circles show `f1` (0.774 against 0.5 to 0.98, agrees), `precision`, and `recall` (0.75 against 0.45 to 0.98, agrees); teal square oracle (1 against 0.99 to 1, agrees); vermilion triangle random control (0.194 against 0 to 0.55, agrees).

![Fig. 2](../claimcheck_benchmark/figures/F2_calibration_and_multiplicity.png)
<!-- caption sidecar: ../claimcheck_benchmark/figures/F2_calibration_and_multiplicity.commentary.md -->

**Fig. 3 | Zero-dependency core execution, PSDI-SHACL conformance, and two-sided Snakemake provenance verification.** Panel a: binomial proportions and exact 95% Clopper-Pearson intervals across stdlib-only core execution (14 of 14 cases against 0.6 to 1, agrees), three-valued interval calibration (12 of 12 cases against 0.6 to 1, agrees), resolution of plain-DCAT PSDI-SHACL violations (23 of 23 records against 0.75 to 1, agrees), published format readback (7 of 8 records against 0.5 to 1, unverifiable), and malformed twin acceptance (0 of 8 records against 0 to 0.5, agrees). Panel b: two-sided Snakemake provenance, column validation, scrutiny, and default dashboard checks showing planted defect detection (10 of 10 fixtures against 0.6 to 1, agrees) beside clean workflow false flags (0 of 8 fixtures against 0 to 0.5, agrees).

![Fig. 3](../claimcheck_benchmark/figures/F3_conformance_and_provenance.png)
<!-- caption sidecar: ../claimcheck_benchmark/figures/F3_conformance_and_provenance.commentary.md -->

**Fig. 4 | Mammalian CRY1 versus CRY2 lid-loop structural rearrangement and selective tryptophan rotamer partitioning.** Panel a: heavy-atom side-chain RMSD versus backbone C-alpha displacement across 25 sites comparing superposed apo mouse CRY1 (7D0M) and CRY2 (7D0N): blue circles mark 17 FAD-pocket sites and vermilion triangles mark 8 sequence-identical `FFQQFFHC` lid-loop sites, refuting zero backbone difference (1.77 Å against 0 Å, refuted) and confirming side-chain rearrangement (3.72 Å against 1.5 to 10 Å, agrees). Panel b: chain-mean Trp `W399` and `W417` `chi2` angles across 9 PDB structures (`CRY1-selective` blue circles below 0 deg, `CRY2-selective` vermilion squares above 0 deg; 9 of 9 PDB structures against 0.6 to 1, agrees).

![Fig. 4](../claimcheck_benchmark/figures/F4_cryptochrome_selectivity_and_belief.png)
<!-- caption sidecar: ../claimcheck_benchmark/figures/F4_cryptochrome_selectivity_and_belief.commentary.md -->

## Tables

**Table 1 | Capability comparison across data validation, workflow provenance, metadata, and statistical claim-checking tools.** Comparison of *Claimcheck* (0.1.0, MIT license) against established scientific Python packages.

| Package | Core deps | Three-valued cluster CI | Multiplicity & belief | Snakemake store grade | FAIR & SHACL readback | Default HTML dashboard |
|---|---|---|---|---|---|---|
| *Pandera* | pandas | Schema bounds only | None | None | None | None |
| *Snakemake* | Python stack | None (task runner) | None | Writes store | Workflow crate | Execution report |
| *mlcroissant* | absl, etils | None | None | None | Croissant loader | None |
| *ro-crate-py* | rocrate | None | None | None | RO-Crate builder | HTML preview |
| *pySHACL* | rdflib | None | None | None | SHACL validator | None |
| *Claimcheck* (this work) | Stdlib only (0) | agrees / refuted / unverifiable | Holm, *maxT*, EVI belief | 5-tier store audit | Croissant, PSDI, RO-Crate | Phosphor SVG + *--serve* |

**Table 2 | Adjudicated zero-dependency core, three-valued calibration, multiplicity family, and binary retrieval confusion claims.** Live verdicts read from *papers/claimcheck_benchmark/results/claims.json*.

| Benchmark check | Cohort | Estimate [95% CI] verdict | Registered |
|---|---|---|---|
| stdlib-only core modules | 14 cases | 14 of 14 [0.768, 1, p = 0.000122] agrees | 0.6 to 1 |
| three-valued calibration | 12 cases | 12 of 12 [0.735, 1, p = 0.000488] agrees | 0.6 to 1 |
| permuted verdict control | 12 cases | 2 of 12 [0.0209, 0.484, p = 0.0386] unverifiable | 0.05 to 0.8 |
| *null_screen* *f_null_1* | 40 clusters | 0.205 [-0.146, 0.498, p = 0.2] agrees | 0 |
| *null_screen* *f_null_2* | 40 clusters | 0.228 [-0.124, 0.524, p = 0.149] agrees | 0 |
| *null_screen* *f_null_3* | 40 clusters | -0.0274 [-0.335, 0.318, p = 0.878] agrees | 0 |
| *null_screen* *f_null_4* | 40 clusters | -0.138 [-0.418, 0.173, p = 0.399] agrees | 0 |
| planted monotone signal | 40 clusters | 0.936 [0.865, 0.966, p = 0.0005] agrees | 0.55 to 0.99 |
| shortlist retrieval *f1* | 60 compounds | 0.774 [0.583, 0.923] agrees | 0.5 to 0.98 |
| shortlist *precision* | 60 compounds | 0.8 [0.579, 1] unverifiable | 0.5 to 0.99 |
| shortlist *recall* | 60 compounds | 0.75 [0.5, 0.941] agrees | 0.45 to 0.98 |
| self-truth oracle *f1* | 60 compounds | 1 [1, 1] agrees | 0.99 to 1 |
| random shortlist *f1* | 60 compounds | 0.194 [0, 0.387] agrees | 0 to 0.55 |

**Table 3 | Adjudicated PSDI-SHACL conformance, multi-format consumer readback, and two-sided Snakemake provenance and dashboard claims.** Live verdicts read from *papers/claimcheck_benchmark/results/claims.json*.

| Conformance or provenance check | Cohort | Estimate [95% CI] verdict | Registered |
|---|---|---|---|
| plain-DCAT PSDI-SHACL fixes | 23 records | 23 of 23 [0.852, 1, p = 2.38e-07] agrees | 0.75 to 1 |
| multi-format readback suite | 8 records | 7 of 8 [0.473, 0.997, p = 0.0703] unverifiable | 0.5 to 1 |
| malformed metadata accepted | 8 records | 0 of 8 [0, 0.369, p = 0.00781] agrees | 0 to 0.5 |
| planted provenance defects | 10 fixtures | 10 of 10 [0.692, 1, p = 0.00195] agrees | 0.6 to 1 |
| clean workflow false flags | 8 fixtures | 0 of 8 [0, 0.369, p = 0.00781] agrees | 0 to 0.5 |

**Table 4 | Adjudicated mammalian CRY1 and CRY2 structural rearrangement, tryptophan rotamer switch, and ChEMBL4257306 SAR claims.** Scored per dataset without cross-target averaging.

| Cryptochrome check | Cohort | Estimate [95% CI] verdict | Registered |
|---|---|---|---|
| rigid lid C-alpha null | 25 sites | 1.77 Å [1.16, 2.31] refuted | 0 Å |
| lid side-chain RMSD shift | 25 sites | 3.72 Å [1.85, 5.8] agrees | 1.5 to 10 Å |
| selective Trp *chi2* sign | 9 PDB structures | 9 of 9 [0.664, 1, p = 0.00391] agrees | 0.6 to 1 |
| +2.0 Å translation ruler | 25 sites | 3.34 Å [2.98, 3.72] agrees | 2.5 to 4.5 Å |
| difluorocarbazole null | 38 clusters | -0.0306 pEC50 [-0.27, 0.178] agrees | 0 pEC50 |
| *xlogp* vs heavy-atom AUROC | 38 clusters | 0.15 [0.0678, 0.247, p = 0.0005] agrees | -0.35 to 0.35 |
| cyclic epimer sign test | 13 blocks | 13 of 13 [1, 1, p = 0.000244] agrees | 0.65 to 1 |
| *Per2-dLuc* vs *FLAG3* offset | 9 compounds | 1.73 pEC50 [1.14, 2.3] agrees | 0.8 to 3 pEC50 |
| *pEC50* self-copy Spearman | 38 clusters | 1 [1, 1, p = 0.0005] agrees | 1 |
| heavy-atom self AUROC diff | 38 clusters | 0 [0, 0, p = 1] agrees | 0 |
| shuffled *pEC50* control | 38 clusters | 0.0148 [-0.14, 0.137, p = 0.893] agrees | 0 |
| uniform random AUROC | 38 clusters | 0.512 [0.45, 0.575, p = 0.864] agrees | 0.5 |

## Extended Data legends

**Extended Data Fig. 1 | Top 10 ChEMBL4257306 carbazole molecules and aligned CRY1 and CRY2 pocket-lid three-dimensional residue displacements.** Panel a: two-dimensional chemical depictions of the top 10 ChEMBL4257306 circadian period modulators ranked by `pEC50` across 247 uncensored compounds (38 clusters). Panel b: residue-by-residue three-dimensional side-chain RMSD (blue bars FAD pocket, vermilion bars `FFQQFFHC` lid loop) and C-alpha displacement (grey bars) between superposed apo CRY1 (7D0M) and CRY2 (7D0N) across 25 sites; no error bars on single crystal pairs.

![Extended Data Fig. 1](../claimcheck_benchmark/figures/F5_cryptochrome_ligands_and_lid_geometry.png)
<!-- caption sidecar: ../claimcheck_benchmark/figures/F5_cryptochrome_ligands_and_lid_geometry.commentary.md -->

## Supplementary text

Generated ledger stage1_atoms/results/atoms.md and token table results/tokens.tsv record every upstream claim file, SHA-256 digest, and printed token value. The companion Journal of Open Source Software submission rendered from the identical token dictionary sits in results/joss/paper.md and /home/ben/code/claimcheck/paper/paper.md.

## Data and code availability

The *Claimcheck* package, CLI entry points (*claimcheck* and *claimcheck-dashboard*), tutorials, and test suite are available under the MIT license at https://github.com/BenCree/claimcheck (local checkout /home/ben/code/claimcheck). Upstream benchmark tables and scripts reside in /home/ben/code/claimcheck/papers/claimcheck_benchmark, and this publishing workflow resides in /home/ben/code/claimcheck/papers/claimcheck_foss_joss.

## References

- Akhtar, Benjelloun, Conforti et al. (2024). Croissant: A Metadata Format for ML-Ready Datasets. Advances in Neural Information Processing Systems (NeurIPS Datasets and Benchmarks).
- Albertoni, Browning, Cox et al. (2024). Data Catalog Vocabulary (DCAT) - Version 3. https://www.w3.org/TR/vocab-dcat-3/.
- Bantilan (2020). pandera: Statistical Data Validation of Pandas Dataframes. Proceedings of the 19th Python in Science Conference (SciPy). doi:10.25080/Majora-342d178e-010
- Clark, Ciccarese, Goble (2014). Micropublications: a semantic model for claims, evidence, arguments and annotations in biomedical communications. Journal of Biomedical Semantics. doi:10.1186/2041-1480-5-28
- Clopper, Pearson (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. Biometrika. doi:10.1093/biomet/26.4.404
- Grossfield, Patrone, Roe et al. (2019). Best Practices for Quantification of Uncertainty and Sampling Quality in Molecular Simulations [Article v1.0]. Living Journal of Computational Molecular Science. doi:10.33011/livecoms.1.1.5067
- Hesterberg (2015). What Teachers Should Know About the Bootstrap: Resampling in the Undergraduate Statistics Curriculum. The American Statistician. doi:10.1080/00031305.2015.1089789
- Holm (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics.
- Knublauch, Kontokostas (2017). Shapes Constraint Language (SHACL). https://www.w3.org/TR/shacl/.
- Miller, Son, Aikawa et al. (2020). Isoform-selective regulation of mammalian cryptochromes. Nature Chemical Biology. doi:10.1038/s41589-020-0505-1
- Miller, Srivastava, Nagai et al. (2021). Structural differences in the minimal catalytic domains of mammalian cryptochromes. Proceedings of the National Academy of Sciences. doi:10.1073/pnas.2026191118
- Miller, Kesherwani, Chan et al. (2022). CRY2 isoform selectivity of a circadian clock modulator with antiglioblastoma efficacy. Proceedings of the National Academy of Sciences. doi:10.1073/pnas.2203936119
- Mölder, Jablonski, Letcher et al. (2021). Sustainable data analysis with Snakemake. F1000Research. doi:10.12688/f1000research.29032.2
- Soiland-Reyes, Sefton, Crosas et al. (2022). Packaging research artefacts with RO-Crate. Data Science. doi:10.3233/DS-210053
- Truchon, Bayly (2007). Evaluating Virtual Screening Methods: Good and Bad Metrics for the ``Early Recognition'' Problem. Journal of Chemical Information and Modeling. doi:10.1021/ci600426e
- Westfall, Young (1993). Resampling-Based Multiple Testing: Examples and Methods for p-Value Adjustment. John Wiley & Sons.
- Wilkinson, Dumontier, Aalbersberg et al. (2016). The FAIR Guiding Principles for scientific data management and stewardship. Scientific Data. doi:10.1038/sdata.2016.18
- Wilson, Bryan, Cranston et al. (2017). Good enough practices in scientific computing. PLOS Computational Biology. doi:10.1371/journal.pcbi.1005510
