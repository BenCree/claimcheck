# csbrt: Open-Source GPU Grand-Canonical Water Replica Exchange, Dual-Estimator Thermodynamics, and OpenFE Relative Free-Energy Preparation

*Open-source software manuscript (Draft v1, 11 December 2026). Package version 0.1.0 (MIT license, commit c258e9f). Written in ASD-STE100 Simple Technical English. Every printed measurement, confidence interval, unit count, p value, R squared, and verdict arrives at build time from a live adjudicated Claimcheck results/claims.json file. Every software version and protocol parameter arrives from config/constants.toml with its source path.*

## Abstract

Occluded water networks shift protein-ligand binding affinities, yet molecular dynamics traps buried waters behind steric barriers. We present *csbrt*, an MIT-licensed Python package uniting Loch 2026.1.0 GPU water sampling, coupled replica-exchange titration, dual estimators, and OpenFE 1.10.0 preparation. Preparation and deterministic seeding pass across 8 of 8 targets (0.6 to 1, agrees) and 8 of 8 targets (0.6 to 1, agrees).

On a cooperative triad model, coupled replica exchange recovers analytical partition free energies within 0.08 kcal/mol across 8 of 8 converged replica-exchange seeds (0.6 to 1, agrees). Independent 1D Grand-Canonical MBAR matches continuous integration within 0.05 kcal/mol across 8 of 8 converged replica-exchange seeds (0.6 to 1, agrees). Calibrated active-mask walls keep dynamics and Monte Carlo Hamiltonians identical at zero ghost bias across 8 of 8 OpenMM wall seeds (0.6 to 1, agrees). Across completed GPU titrations (registered after the data existed), boundary flux separates enclosed pockets from open grooves in 12 of 12 cells (0.7 to 1, agrees).

Across 193 OpenFE 1.10.0 tasks on Hsp90 3RLP, pre-perturbation seeding lowers error on dewetting structural edges by -0.959 kcal/mol (at most 0 kcal/mol, agrees). Across all edges, trapped water on triad expulsion leaves net change at -0.544 kcal/mol (at most 0 kcal/mol, unverifiable). Mammalian CRY1 and CRY2 structures pass neutral-charge verification across 24 of 24 verified crystal structures (0.8 to 1, agrees). Coupled titrations yield monotone isotherms on CRY1 (0.983 vs 0.9 to 1, agrees) and CRY2 (0.968 vs 0.9 to 1, agrees).

## Introduction

Ordered water molecules inside protein binding cavities mediate polar bridges, screen electrostatics, and shift ligand binding free energies (Abel et al. 2008; Darby et al. 2019; Wahl and Smieško 2019). When a chemical modification displaces or admits a buried water molecule, standard molecular dynamics cannot equilibrate pocket hydration within routine nanosecond windows (Ross et al. 2015; Bruce Macdonald et al. 2018; Ge et al. 2022). Kinetic trapping produces starting-state hysteresis and corrupts relative binding free-energy (RBFE) predictions across congeneric series (Mey et al. 2020; Ross et al. 2020; Ross et al. 2023).

Grand canonical Monte Carlo (GCMC) sampling (Adams 1974; Adams 1975; Woo et al. 2004) addresses this barrier by inserting and deleting water inside a pocket sphere at fixed chemical potential. Two distinct computational tasks rely on GCMC water sampling in structure-based drug discovery (Deng and Roux 2008; Ross et al. 2017). First, Grand Canonical Integration (GCI) titrates the dimensionless Adams parameter across coupled states to measure the transfer free energy of a cooperative water network (Ross et al. 2015; Ross et al. 2017). Second, pre-perturbation GCMC equilibrates buried hydration shells before launching alchemical RBFE transformations (Baumann et al. 2026; Hui and de Groot 2026).

Practitioners currently lack a single open-source GPU workflow that connects rigorous grand-canonical water thermodynamics with modern hybrid-topology alchemical execution and automated provenance verification (Hahn et al. 2022; Hatch et al. 2025; Amaro et al. 2025). Target users include computational chemists, biophysicists, and medicinal-chemistry teams studying water-mediated ligand selectivity on commodity CUDA workstations and clusters.

Existing simulation packages cover separate pieces of this problem, as summarised in Table 1. The OpenMM plugin *grand* (Samways et al. 2020; Melling et al. 2023) provides open-source GCMC and GCI scripts, yet evaluates trial moves through host-coupled OpenMM calls rather than batched CUDA kernels. Conversely, *loch* (Hedges et al. 2019; Hedges et al. 2024) accelerates batched approximate-potential Gelb-PME (Gelb 2003) water moves on GPUs, yet ships without coupled adjacent-Adams replica exchange, calibrated boundary confinement, or 1D Grand-Canonical MBAR analysis. Legacy Monte Carlo code *ProtoMS* (Ross et al. 2015; Ross et al. 2017) runs CPU GCI without GPU dynamics or OpenFE topologies. Modern *OpenFE* (Baumann et al. 2026) executes GPU hybrid-topology RBFE without grand-canonical water preparation, whereas *FEP+* and *WaterMap* (Abel et al. 2008; Wang et al. 2015; Ross et al. 2020) remain proprietary.

The *csbrt* package (Fig. 1) closes this open-source gap. It unites coupled CUDA replica exchange, calibrated active-mask walls, dual free-energy estimators, and OpenFE 1.10.0 hybrid-topology hydration handoff.

## Results

### Modular package architecture and multi-target workflow verification

The *csbrt* package validates receptor hydration modes, formal ligand charges, connected alchemical networks, and collision-free deterministic random seeds across every benchmark target (Fig. 1). Installed from *pyproject.toml* and *environment.yml* (Python 3.12, CUDA 12.8, OpenMM >= 8.1, Sire 2026.1.0, Loch 2026.1.0, and OpenFE 1.10.0), *cli.py* exposes per-stage commands *csbrt-preprocess*, *csbrt-equilibrate*, *csbrt-gcmc*, *csbrt-gci-rex*, *csbrt-fep*, and *csbrt-analysis*. Each stage records SHA-256 input, parameter, and source-file digests before writing atomic JSON completion receipts.

Receptor and ligand preparation in *prepare_system.py* and *prepare_fep.py* enforces explicit hydration protocols rather than implicit defaults. Under *unseeded_dry*, crystallographic waters are stripped prior to bulk solvation. Under *crystal_retained*, deposited crystal waters are normalised and preserved. Under *gcmc_seeded*, equilibrated physical waters within 10.0 Å of either alchemical end state are Kabsch-aligned and handed to OpenFE 1.10.0 *RelativeHybridTopologyProtocol* (Baumann et al. 2026). Requesting unmasked *gcmc_active* inside constant-pressure *OpenFE* sampling raises an immediate *NotImplementedError* because *OpenFE* lacks per-particle ghost-water nonbonded masks.

Across the public *water_set* benchmark (Ross et al. 2023), target normalisation, charge conservation, and graph checks pass on 8 of 8 targets (exact 95% CI 0.631 to 1, p = 0.00781; agrees) against 0.6 to 1. Deterministic 31-bit seed derivation in *seeding.py* produces collision-free streams across 8 of 8 targets (exact 95% CI 0.631 to 1, p = 0.00781; agrees) against 0.6 to 1. Known-answer checks confirm crystal-water preservation under *crystal_retained* in 8 of 8 targets (exact 95% CI 0.631 to 1, p = 0.00781; agrees) against 0.6 to 1. Under *unseeded_dry*, deposited water retention equals 0 molecules (95% CI 0 to 0, 8 targets; agrees) against 0 molecules. A seeded uniform random draw against target edge count remains unresolved at 0.217 (95% CI -0.641 to 0.899, 8 targets, p = 0.599, R² = 0.047; unverifiable) against 0 (Table 2).

### Pedagogical model-system verification of replica-exchange GCI and active-mask walls

Coupled adjacent-Adams replica exchange in *gci_rex.py* and *gci_analyse.py* recovers exact analytical water-network free energies with dual-estimator parity, while active-mask confinement eliminates ghost-water wall bias (Fig. 2). Independent single-Adams GCMC windows often invert occupancy order near sharp cooperative wetting transitions, breaking inverse interpolation (Ross et al. 2017; Hatch et al. 2025). An uncalibrated hard wall shrinks cavity volume, whereas an unmasked harmonic wall biases inactive ghost waters during trial insertions.

To verify statistical mechanics against analytical ground truth before simulating proteins, we constructed a grand-canonical cooperative triad model (Fig. 2). The model compares a cooperative triad against a displaced pair across 36 coupled Adams states (-30.0 to -4.0, 64 swap sweeps per cycle). Continuous grand-potential GCI recovers analytical partition free energies within 0.08 kcal/mol across 8 of 8 converged replica-exchange seeds (exact 95% CI 0.631 to 1, p = 0.00781; agrees) against 0.6 to 1. On identical trajectories, 1D Grand-Canonical MBAR (Shirts and Chodera 2008; Hénin et al. 2022) matches continuous GCI within 0.05 kcal/mol across 8 of 8 converged replica-exchange seeds (exact 95% CI 0.631 to 1, p = 0.00781; agrees) against 0.6 to 1. An earlier single-sweep coarse-grid run scored 6 of 8 replica-exchange seeds (exact 95% CI 0.349 to 0.968, p = 0.289; unverifiable) against 0.6 to 1. We preserve that run unmodified to show why transition density and multi-sweep exchange matter.

In parallel, we verified disjoint *outer_bulk* and *inner_cavity* boundary mechanics on the OpenMM Reference platform (Fig. 2). Using 64-point Gauss-Legendre quadrature, *calibrate_effective_inner_radius* solves for *r_in* and *r_gcmc* so single-particle effective volume equals nominal sphere volume. Per-particle flag *gci_is_active* sets inner confinement to 1 for active waters and 0 for ghosts, preserving *H_MD = H_GCMC*. Outer repulsion, active confinement, and zero ghost-water bias hold across 8 of 8 OpenMM wall seeds (exact 95% CI 0.631 to 1, p = 0.00781; agrees) against 0.6 to 1. Pre-launch staging across 6 physical systems (96 tasks) passes in 12 of 12 cells (exact 95% CI 0.735 to 1, p = 0.000488; agrees) against 0.7 to 1. Receipt controls refuse corrupted twins in 8 of 8 receipt fixtures (exact 95% CI 0.631 to 1, p = 0.00781; agrees) against 0.6 to 1. Clean receipt twins score 0 of 8 receipt fixtures (exact 95% CI 0 to 0.369, p = 0.00781; agrees) against 0 to 0.37. The Gaussian null contrast reads -0.162 kcal/mol (95% CI -0.385 to 0.0633, 8 seeds; agrees) against -0.9 to 0.9 kcal/mol (Table 2).

### Permeable versus active-mask restrained GPU titrations across enclosed cavities and open grooves

Natural protein-ligand enclosure seals buried cooperative water networks without artificial boundary walls, whereas open surface grooves experience inward solvent diffusion unless restrained (Fig. 3). We evaluated the completed pre-reboot GPU slice of coupled 36-window CUDA GCMC+MD replica-exchange titrations (4.0 Å sphere, 14.4 ns coupled MD per run) across enclosed cavities and solvent-exposed controls. Every claim on this completed slice was registered after the data existed before inspecting summary tables, while full 8-seed prospective claims remain queued.

All completed GPU runs (registered after the data existed) pass SHA-256 checkpoint, swap-graph, ghost-reserve, and outer-wall checks in 15 of 15 tasks (exact 95% CI 0.782 to 1, p = 0.000061; agrees) against 0.75 to 1. Reconciled wall-clock GPU cost averages 1.52 GPU-h (95% CI 1.07 to 1.99, 15 tasks; agrees) against 0.1 to 6 GPU-h. Across *seed_00* cells, low-potential MD flux (-30.0) separates enclosed or restrained cavities from permeable open sites in 12 of 12 cells (exact 95% CI 0.735 to 1, p = 0.000488; agrees) against 0.7 to 1. Measuring post-GCMC occupancy alone leaves permeable open cells partially emptied by subsequent deletions, reading 10 of 12 cells (exact 95% CI 0.516 to 0.979, p = 0.0386; unverifiable) against 0.7 to 1. Single-seed dual-estimator parity within tight tolerance reads 10 of 12 cells (exact 95% CI 0.516 to 0.979, p = 0.0386; unverifiable) against 0.7 to 1 (Table 2).

Within individual targets scored over 36 windows (registered after the data existed), Hsp90 3RLP bound to *cmpd_7* (Kung et al. 2011) yields monotone permeable adsorption at 0.97 (95% CI 0.911 to 0.992, 36 windows, p = 0.0005, R² = 0.941; agrees) against 0.85 to 1. The corresponding shuffled-window null control reads -0.000929 (95% CI -0.357 to 0.376, 36 windows, p = 0.996, R² = 0.000001; agrees) against -0.55 to 0.55. Because Hsp90 3RLP naturally encloses the triad (Fig. 3), permeable and restrained occupancies agree within 0.177 waters (95% CI 0.1 to 0.26, 36 windows; agrees) against 0 to 0.35 waters. Conversely, solvent-exposed TAF1(2) 5I1Q experiences inward MD water diffusion, shifting permeable occupancy above restrained confinement by 3.01 waters (95% CI 2.26 to 3.75, 36 windows; agrees) against 0.35 to 8 waters. This contrast motivates CLI flag *boundary-mode permeable* for occluded pockets and *boundary-mode restrained* for solvent-connected grooves.

### Hsp90 3RLP Stage-1 calibration, overlap rescue, and 193-task OpenFE Stage-2 RBFE benchmark

Calibrated Loch GCMC seeding and denser alchemical lambda schedules establish verified hybrid-topology RBFE execution across all Hsp90 3RLP hydration regimes (Fig. 4, Extended Data Fig. 1). In public *hsp90_kung* inputs (Ross et al. 2023), 3 stripped 3RLP waters (*W901*, *W902*, *W903*) define 6 *dewet_structural*, 3 *labile*, and 4 *intact_structural* edges. Staging in *prepare_fep.py* validates all 13 of 13 edges (exact 95% CI 0.753 to 1, p = 0.000244; agrees) across *unseeded_dry*, *crystal_retained*, and *gcmc_seeded* modes with zero formal charge change, registered at 0.7 to 1. Two-sided OpenFE receipt checkers refuse 8 of 8 fixtures (exact 95% CI 0.631 to 1, p = 0.00781; agrees) against 0.6 to 1 and flag 0 of 8 fixtures (exact 95% CI 0 to 0.369, p = 0.00781; agrees) clean twins against 0 to 0.4.

Pre-perturbation Loch calibration (2,000 attempts every 0.2 ps over 0.5 ns) averages 470 (95% CI 427 to 509, 8 S0 runs; agrees) accepted moves against at least 50. Accepted water moves exceed 50 across 8 of 8 S0 runs (exact 95% CI 0.631 to 1, p = 0.00781; agrees) against 0.6 to 1. Across the 11-window Stage-1 slice, all tasks pass structural and seed-ledger checks in 9 of 9 tasks (exact 95% CI 0.664 to 1, p = 0.00391; agrees) against 0.65 to 1. Adjacent MBAR state overlap clears 0.03 (Mey et al. 2020) on 8 of 9 tasks (exact 95% CI 0.518 to 0.997, p = 0.0391; unverifiable) against 0.65 to 1. Upgrading ring-breaking *cmpd_9* to *cmpd_7* (Extended Data Fig. 1) to 22 windows (5.0 ns each) rescues overlap above 0.03 on 15 of 15 tasks (exact 95% CI 0.782 to 1, p = 0.000061; agrees) against 0.75 to 1. Leg-minimum identity holds at 1 (95% CI 1 to 1, 15 tasks, p = 0.0005, R² = 1; agrees) against 1 to 1, beside a Gaussian random control of 0.321 (95% CI -0.265 to 0.745, 15 tasks, p = 0.236, R² = 0.103; agrees) against -0.75 to 0.75 (Table 3).

Across the 193-task OpenFE 1.10.0 Stage-2 benchmark on Hsp90 3RLP (5 replicates across 3 modes), *gcmc_seeded* lowers error on dewetting structural edges (Fig. 5). On *dewet_structural* edges (Fig. 4), *gcmc_seeded* lowers paired mean absolute error (MAE) versus *unseeded_dry* by -0.959 kcal/mol (95% CI -1.47 to -0.445, 6 edges, p = 0.067; agrees) against at most 0 kcal/mol. Across replicates, *gcmc_seeded* achieves a pooled standard error of 0.441 kcal/mol (95% CI 0.37 to 0.546, 13 edges; agrees) against 0 to 1.5 kcal/mol. Deterministic variance homogeneity across mixed water regimes scores 0 (refuted over 13 edges) against 1, and self-copy MAE difference reads 0 kcal/mol (95% CI 0 to 0, 13 edges, p = 1; agrees) against 0 kcal/mol.

Across all 13 edges, net MAE change remains unresolved for *gcmc_seeded* at -0.544 kcal/mol (95% CI -1.72 to 0.805, 13 edges, p = 0.444; unverifiable) against at most 0 kcal/mol. All-edge *crystal_retained* MAE change similarly reads -0.607 kcal/mol (95% CI -2.33 to 1.05, 13 edges, p = 0.525; unverifiable) against at most 0 kcal/mol (Table 3). Rank-order difference versus no-GCMC OpenFE 2024 reads 0.0606 (95% CI -0.411 to 0.516, 13 edges, p = 0.76; unverifiable) against -0.2 to 0.8. Ligand MAE difference versus FEP+ 21-4 reads 0.388 kcal/mol (95% CI -0.0844 to 1.04, 11 ligands, p = 0.206; unverifiable) against -0.5 to 0.5 kcal/mol. Heavy-atom baseline correlation reads 0.273 (95% CI -0.354 to 0.721, 13 edges, p = 0.374, R² = 0.0743; unverifiable) against 0, beside a permuted affinity control of 0.0303 (95% CI -0.565 to 0.538, 13 edges, p = 0.922, R² = 0.000918; unverifiable) against 0. Individual edge errors in Fig. 5 explain this full-network spread. On triad-expulsion edge *cmpd_13* to *cmpd_17*, waters pre-seeded around *cmpd_13* remain trapped during fixed-water-count NPT sampling, whereas *unseeded_dry* starts dry.

### Verified mammalian CRY1 and CRY2 structures and coupled conserved-water titrations

Verified pH 7.0 mammalian Cryptochrome-1 (CRY1) and Cryptochrome-2 (CRY2) crystal structures (Miller et al. 2021; Miller et al. 2022) establish clean starting states without cross-target pooling (Extended Data Fig. 2, Extended Data Fig. 3). Every solvated AMBER topology passes OpenMM neutral-charge readback across 24 of 24 verified crystal structures (exact 95% CI 0.858 to 1, p = 1.19e-07; agrees) against 0.8 to 1. Backbone NME/ACE loop-gap capping passes across 24 of 24 verified crystal structures (exact 95% CI 0.858 to 1, p = 1.19e-07; agrees) against 0.8 to 1. Planted defective structure fixtures score 0 of 8 fixtures (exact 95% CI 0 to 0.369, p = 0.00781; agrees) against 0 to 0.45. After 1.0 ns CUDA NPT equilibration, Ramachandran allowed residue share averages 0.997 (95% CI 0.996 to 0.998, 24 verified crystal structures; agrees) against 0.9 to 1. CRY2 pocket RMSD normality passes across 8 of 8 verified crystal structures (exact 95% CI 0.631 to 1, p = 0.00781; agrees) against 0.5 to 1. CRY1 pocket RMSD normality scores 14 of 15 verified crystal structures (exact 95% CI 0.681 to 0.998, p = 0.000977; unverifiable) against 0.7 to 1 (Table 4).

Scored per isoform across FAD-pocket hydration sites (Extended Data Fig. 3), CRY1 occupancy negatively tracks normalised B-factor at -0.561 (95% CI -0.761 to -0.285, 40 sites, p = 0.0005, R² = 0.315; agrees) against -1 to -0.05. The CRY1 Gaussian random control reads -0.276 (95% CI -0.554 to 0.0488, 40 sites, p = 0.0905, R² = 0.0762; agrees) against -0.65 to 0.65. On CRY2, solute enclosure tracks cross-crystal occupancy at 0.741 (95% CI 0.216 to 0.96, 11 sites, p = 0.014, R² = 0.549; agrees) against -0.1 to 1, while B-factor correlation reads 0.272 (95% CI -0.604 to 0.831, 11 sites, p = 0.446, R² = 0.0742; unverifiable) against -1 to -0.05. Live AMBER and *gci_rex.py* readiness checks pass across 8 of 8 cases (exact 95% CI 0.631 to 1, p = 0.00781; agrees) against 0.5 to 1. Planted clashing or truncated fixtures score 0 of 8 cases (exact 95% CI 0 to 0.369, p = 0.00781; agrees) against 0 to 0.5.

Coupled 36-window CUDA GCMC+MD replica-exchange titrations (4.0 Å sphere, 100 ghost waters, 21.6 ns coupled MD per site) yield monotone water adsorption isotherms on conserved mammalian CRY1 and CRY2 structural waters (Fig. 6). Each isoform is analysed independently and never averaged across targets. On CRY1 (7DLI with KL001), conserved site *CRY1_W01* near His355 yields monotone adsorption with Spearman correlation 0.983 (95% CI 0.951 to 0.992, 36 windows, p = 0.0005, R² = 0.966; agrees) against 0.9 to 1. Its shuffled-window random control reads 0.129 (95% CI -0.27 to 0.499, 36 windows, p = 0.447, R² = 0.0166; agrees) against -0.5 to 0.5.

On CRY2 (7V8Z with SHP656), conserved site *CRY2_W02* near Trp370 and His373 achieves monotone adsorption at 0.968 (95% CI 0.905 to 0.988, 36 windows, p = 0.0005, R² = 0.937; agrees) against 0.9 to 1. The *CRY2_W02* shuffled-window control reads 0.242 (95% CI -0.104 to 0.569, 36 windows, p = 0.163, R² = 0.0587; unverifiable) against -0.5 to 0.5 (Table 4). Homologous CRY2 site *CRY2_W01* near His373 reaches Spearman correlation 0.96 (95% CI 0.898 to 0.982, 36 windows, p = 0.0005, R² = 0.921; unverifiable) against 0.9 to 1, astride its lower target bound. Its shuffled-window control reads 0.208 (95% CI -0.132 to 0.514, 36 windows, p = 0.222, R² = 0.0432; unverifiable) against -0.5 to 0.5. Single-replicate window residuals versus smooth 1D MBAR curves read 0.249 waters (95% CI 0.187 to 0.323, 36 windows; refuted) on *CRY1_W01* against 0 to 0.12 waters. On *CRY2_W01*, single-replicate MBAR residual reads 0.444 waters (95% CI 0.342 to 0.548, 36 windows; refuted) against 0 to 0.12 waters, motivating multi-seed replicates while MBAR reweighting stabilises integration.

## Discussion

The empirical benchmarks establish both what *csbrt* solves today and where physical boundaries remain. First, pre-perturbation *gcmc_seeded* handoff improves OpenFE 1.10.0 accuracy when buried waters rehydrate stripped pockets, as shown on Hsp90 3RLP *dewet_structural* edges. However, fixed-water-count NPT sampling cannot delete buried waters displaced at the opposite alchemical end state, such as *cmpd_13* to *cmpd_17*. When an occluded cavity blocks water escape over 5.0 ns windows, trapped pre-seeded waters pay a steric penalty. Resolving expulsion edges requires coupling grand-canonical deletion to the alchemical coordinate or applying an explicit thermodynamic GCI cycle.

Second, our permeable-versus-restrained GPU comparisons clarify sphere boundary selection in GCI. Naturally enclosed receptor-ligand cavities prevent bulk water entry at low chemical potential without artificial walls, so flag *boundary-mode permeable* avoids outer-shell caging perturbations. Conversely, open grooves such as TAF1(2) 5I1Q experience continuous inward MD water diffusion across an unrestrained boundary. Such solvent-exposed sites require flag *boundary-mode restrained* to define a local cavity partition function, trading off first-shell bulk exchange.

Third, single-replicate 36-window titrations on multi-water cryptochrome spheres (*CRY1_W01* and *CRY2_W01*) exhibit window-to-window occupancy noise exceeding tight analytical tolerances. Although 1D Grand-Canonical MBAR reweights all 36 states into a monotone curve without isotonic clipping, empirical intervals require multi-seed replicates.

Two active extensions build directly on this open-source release. First, full 8-seed GPU replica-exchange arrays for permeable-versus-restrained receptor benchmarks and multi-ligand cryptochrome FAD titrations are executing to supply multi-seed Student-t intervals. Second, combining *gci_rex.py* active-mask ghost reservoirs with constant-volume alchemical replica exchange provides a direct path toward open-source inside-window grand-canonical RBFE without proprietary engines.

## Closing

The open-source *csbrt* package validates multi-mode receptor preparation across 8 of 8 targets (0.6 to 1, agrees). Coupled replica-exchange GCI recovers analytical cooperative partition functions across 8 of 8 converged replica-exchange seeds (0.6 to 1, agrees). Independent 1D Grand-Canonical MBAR matches continuous GCI across 8 of 8 converged replica-exchange seeds (0.6 to 1, agrees). Calibrated active-mask confinement enforces zero ghost-wall bias across 8 of 8 OpenMM wall seeds (0.6 to 1, agrees). In OpenFE 1.10.0, *gcmc_seeded* lowers Hsp90 3RLP *dewet_structural* MAE by -0.959 kcal/mol (at most 0 kcal/mol, agrees), and coupled titrations yield monotone isotherms on CRY1 (0.983 vs 0.9 to 1, agrees) and CRY2 (0.968 vs 0.9 to 1, agrees).

## Methods

**Grand-canonical ensemble and Adams parameter.** Water trials in sphere volume *V_0 = (4/3) pi R* cubed follow (Adams 1974; Adams 1975) *B = mu / kT + ln(V_0 / V_std)*. Here *T* equals 300.0 K (*kT* = 0.596 kcal/mol), *mu* denotes excess chemical potential, and *V_std* equals 30.345 cubic Å for standard liquid water. Bulk TIP3P equilibrium (*mu_hyd* = -6.09 kcal/mol) defines *B_equil* (-8.04 at *R* = 4.0 Å). In *gci_common.py*, *csbrt* anchors the sphere with one massless non-interacting dummy particle (*DUM:SPH*) and reads back *loch* exponentials to verify *B*.

**Loch empty-sphere Hastings symmetry wrapper.** Inspection of third-party *loch* revealed an internal proposal asymmetry at empty-sphere occupancy *N* = 0. For *N* at least 1, *loch* proposes insertions and deletions with equal probability 0.5. At *N* = 0, *loch* proposes insertions with probability 1 without halving acceptance, overweighting *N* at least 1 states by factor 2 (-0.413 kcal/mol at 300.0 K). In *gci_rex.py*, *apply_n0_hastings_symmetry_mask* wraps GPU acceptance arrays and draws a seeded Bernoulli virtual-deletion mask at *N* = 0. This wrapper restores exact Hastings detailed balance (Hatch et al. 2025) without modifying installed *loch*.

**Coupled adjacent-Adams replica exchange and VRAM multiplexing.** In *gci_rex.py*, *M* states *B_0 < ... < B_(M-1)* run Langevin dynamics (2.0 fs step) interleaved with CUDA Gelb-PME GCMC (400 attempts per cycle). Potential energy *U(X)* does not depend on *B_k*. Swapping walkers *i* and *j* with active cell water counts *N_tot,i* and *N_tot,j* uses Metropolis probability *p_acc = min(1, exp[(N_tot,i - N_tot,j)(B_j - B_i)])*. Using *N_tot* preserves detailed balance across permeable boundaries and reduces to *N_sphere* under impermeable confinement. Each cycle executes 64 alternating even and odd swap sweeps and logs round trips (Hénin et al. 2022). On receptors exceeding 60,000 atoms, *MultiprocessLochBackend* multiplexes 36 walkers across flag *max-active-contexts* (4 GPU slots by default), keeping VRAM below 3 GiB. Each walker derives 5 independent 31-bit sub-seeds from *numpy.random.SeedSequence*.

**Volume-calibrated active-mask boundary confinement.** Under flag *boundary-mode restrained*, *gci_rex.py* partitions water oxygens into *outer_bulk* and *inner_cavity* sets. An outer flat-bottom harmonic wall (*k_wall* = 80,000 kJ/(mol nm²), equal to 191.20 kcal/(mol Å²)) repels *outer_bulk* oxygens outside *r_wall*, preventing bulk ghost poisoning. Inner potential *u_in(r) = 0.5 k_wall gci_is_active max(0, r - r_in)²* confines active waters (*gci_is_active* = 1) with zero ghost force (*gci_is_active* = 0), maintaining *H_MD = H_GCMC*. Using 64-point Gauss-Legendre quadrature over margin 0.36 Å (20 kT barrier at *r_gcmc = r_in + 0.36 Å*), *calibrate_effective_inner_radius* solves *V_eff(r_in) = V_0*. Shifting *B_loch = B + ln(V_gcmc / V_0)* matches chemical potential *mu* to the unrestrained sphere.

**Dual Ross-2017 GCI and 1D Grand-Canonical MBAR estimators.** In *gci_analyse.py*, equilibration cutoffs and effective sample counts (*N_ind*) follow Chodera (Chodera 2016) and Grossfield initial-positive-sequence autocorrelation (Grossfield et al. 2019). Network transfer free energies follow Ross et al. (Ross et al. 2017) *dF_transfer(N) = kT [N(B_N - B_equil) - integral <N(B)> dB]*. Continuous grand-potential hydration free energies follow *dOmega(B_equil) = -kT integral <N(B)> dB*. Independently, *compute_grand_canonical_mbar* forms reduced grand-canonical potential differences *u_l(X, N) - u_k(X, N) = -N(B_l - B_k)*. Solving the 1D MBAR equations (Shirts and Chodera 2008) over unique integer occupancies yields quadrature-free free energies *f(B)*, smooth isotherms *<N(B)>_MBAR*, and overlap matrices.

**OpenFE hybrid-topology handoff and statistical adjudication.** In *prepare_fep.py* and *run_fep_leg.py*, Loch AMBER restarts undergo triclinic minimum-image wrapping, receptor Kabsch alignment, and zero-ghost verification. Physical waters within 10.0 Å of either end state enter OpenFE 1.10.0 *RelativeHybridTopologyProtocol* legs. Each leg uses OpenFF 2.2.0, ff14SB, TIP3P, and 4.0 fs hydrogen mass repartitioning (Hopkins et al. 2015; Eastman et al. 2017). Claimcheck adjudicates all claims inside Snakemake (Mölder et al. 2021) using 95% cluster bootstrap or exact Clopper-Pearson intervals (Clopper and Pearson 1934). Each claim agrees, is refuted, or is unverifiable against its pre-registered target, and targets are never pooled. We read every result in this document at build time from the claims.json files named in atom_claims.tsv: 62 claims from 6 claims files. Protocol constants live in config/constants.toml with each source path. The verdicts use these digests of claimcheck relate.py: 65affe532b64310c (no committed relate.py has this digest; 3 files), 34b19117227b60b0 (claimcheck commit 37339cc; 2 files), 06a53c4bf7088d50 (claimcheck commit 96b9697; 1 file). Results/digests.tsv lists each checker and context.toml digest. Results/tokens.tsv lists every printed token and its source. Each rebuild re-reads every claims file and stops if any verdict changes.

## Figure legends

**Fig. 1 | Architecture and coupled thermodynamic modules of the csbrt open-source package.** Conceptual software schematic connecting receptor preparation, Loch CUDA grand-canonical equilibration, coupled adjacent-Adams replica-exchange titration (*gci_rex.py*), dual Ross-2017 and 1D Grand-Canonical MBAR estimators (*gci_analyse.py*), and OpenFE 1.10.0 hybrid-topology relative binding free-energy execution (*prepare_fep.py* and *run_fep_leg.py*). Solid boxes denote validated modules; no empirical data or error bars are plotted.

![Fig. 1](results/figs/F1_architecture.png)
<!-- caption sidecar: results/figs/F1_architecture.commentary.md -->

**Fig. 2 | Analytical cooperative water-network recovery and active-mask boundary-wall verification.** Panel a: synthetic cooperative network across 36 Adams windows (8 converged replica-exchange seeds). Points show seed-mean occupancy; error bars show 95% Student-t intervals; blue circles mark intact triad, vermilion squares mark displaced site. Partition recovery passes in 8 of 8 converged replica-exchange seeds against 0.6 to 1 (agrees); dual-estimator parity passes in 8 of 8 converged replica-exchange seeds against 0.6 to 1 (agrees). Panel b: OpenMM Reference radial potential around a 4.0 Å sphere (8 OpenMM wall seeds); blue circles outer wall, vermilion squares active wall, green dots ghost wall (8 of 8 OpenMM wall seeds against 0.6 to 1, agrees).

![Fig. 2](/home/ben/code/projects/free-energy/csbrt-gcmc-fep/experiments/free-energy/permeable_vs_restrained_water_network/figures/cooperative_network_dual_estimator.png) ![Fig. 2](/home/ben/code/projects/free-energy/csbrt-gcmc-fep/experiments/free-energy/permeable_vs_restrained_water_network/figures/wall_potential_verification.png)
<!-- caption sidecar: /home/ben/code/projects/free-energy/csbrt-gcmc-fep/experiments/free-energy/permeable_vs_restrained_water_network/figures/cooperative_network_dual_estimator.commentary.md -->

**Fig. 3 | Permeable versus active-mask restrained GPU replica-exchange isotherms across enclosed pockets and open solvent sites.** Coupled 36-window CUDA replica-exchange isotherms (4.0 Å sphere) across 6 systems, registered after the data existed: Hsp90 3RLP *cmpd_7* (a), Hsp90 3RLP *cmpd_9* (b), EV-A71 2A *HS001* (c), dry-initialized Thrombin 2ZFF *S1* (d), open TAF1(2) 5I1Q groove (e), and Bulk TIP3P (f). Points show window tail-mean occupancy (blue circles permeable, vermilion squares restrained); no error bars on single-seed traces. Low-Adams flux separates regimes in 12 of 12 cells against 0.7 to 1 (agrees).

![Fig. 3](/home/ben/code/projects/free-energy/csbrt-gcmc-fep/experiments/free-energy/permeable_vs_restrained_water_network/figures/seed00_permeable_vs_restrained_isotherms.png)
<!-- caption sidecar: /home/ben/code/projects/free-energy/csbrt-gcmc-fep/experiments/free-energy/permeable_vs_restrained_water_network/figures/seed00_permeable_vs_restrained_isotherms.commentary.md -->

**Fig. 4 | Studied Hsp90 3RLP ligand scaffolds and three-dimensional pocket hydration handoff.** Panel a: two-dimensional structures of public *hsp90_kung* ligands *cmpd_7*, *cmpd_9*, *cmpd_13*, and *cmpd_17* highlighting scaffold cyclization and water-displacing substituents. Panel b: ray-traced Hsp90 3RLP pocket around bicyclic *cmpd_9* (orange sticks) comparing clashing static crystal waters (red spheres, pink dashes) against equilibrated Loch *gcmc_seeded* pocket water oxygens (blue spheres). No error bars are drawn on single coordinate frames.

![Fig. 4](results/figs/F4a_hsp90_ligands_2d.png) ![Fig. 4](/home/ben/code/projects/free-energy/csbrt-gcmc-fep/experiments/free-energy/hsp90_3rlp_pymol_visuals/figures/pymol_04_crystal_vs_gcmc_seeded_cmpd9.png)
<!-- caption sidecar: results/figs/F4a_hsp90_ligands_2d.commentary.md -->

**Fig. 5 | Single-engine OpenFE Stage-2 relative binding free-energy predictions across Hsp90 3RLP hydration modes.** Human Hsp90 3RLP (*hsp90_kung*), 13 edges (5 replicates at 5.0 ns per window; 193 accepted tasks). One point is one edge replicate-mean prediction against experiment: grey circles *unseeded_dry*, blue squares *crystal_retained*, red triangles *gcmc_seeded*, dashed diagonal y = x; no error bars on overview means. On *dewet_structural* edges, *gcmc_seeded* changes MAE by -0.959 kcal/mol against at most 0 kcal/mol (agrees); across all edges the difference is -0.544 kcal/mol against at most 0 kcal/mol (unverifiable).

![Fig. 5](/home/ben/code/projects/free-energy/csbrt-gcmc-fep/experiments/free-energy/hsp90_3rlp_openfe/figures/openfe_stage2_ddg_scatter.png)
<!-- caption sidecar: /home/ben/code/projects/free-energy/csbrt-gcmc-fep/experiments/free-energy/hsp90_3rlp_openfe/figures/openfe_stage2_ddg_scatter.commentary.md -->

**Fig. 6 | Coupled CUDA replica-exchange isotherms and 1D Grand-Canonical MBAR curves for conserved mammalian CRY1 and CRY2 pocket waters.** Mammalian CRY1 (7DLI + KL001, blue circles *CRY1_W01*) and CRY2 (7V8Z + SHP656, orange squares *CRY2_W01*, green triangles *CRY2_W02*), 36 windows per site (4.0 Å sphere, 21.6 ns coupled MD per site). Points show window tail-mean occupancy; error bars show 95% autocorrelation-adjusted intervals; solid curves show 1D Grand-Canonical MBAR isotherms; dashed line marks -8.04. Rank monotonicity reads 0.983 on *CRY1_W01* against 0.9 to 1 (agrees) and 0.968 on *CRY2_W02* against 0.9 to 1 (agrees).

![Fig. 6](/home/ben/code/projects/free-energy/csbrt-gcmc-fep/experiments/free-energy/cry1_cry2_nonlabile_water_gci/figures/cry1_cry2_nonlabile_gci_rex_isotherms.png)
<!-- caption sidecar: /home/ben/code/projects/free-energy/csbrt-gcmc-fep/experiments/free-energy/cry1_cry2_nonlabile_water_gci/figures/cry1_cry2_nonlabile_gci_rex_isotherms.commentary.md -->

## Tables

**Table 1 | Feature comparison of open-source and commercial biomolecular hydration and free-energy packages.** Capabilities of *csbrt* (0.1.0, MIT license) compared against published molecular simulation software.

| Package | License | Coupled GPU REX | Boundary mode | Estimator | RBFE handoff | Provenance |
|---|---|---|---|---|---|---|
| *loch* | GPL / OSS | None (single B) | Unrestrained sphere | Raw occupancy | Manual | Log files |
| *grand* | MIT / OSS | Python OpenMM | Sphere or bulk | Ross-2015/2017 GCI | None built in | Text logs |
| *ProtoMS* | GPL / OSS | CPU GCMC REX | Hard CPU sphere | Ross-2015/2017 GCI | CPU single-top | Output text |
| *OpenFE* | MIT / OSS | Alchemical HREX | Bulk NPT box | Alchemical MBAR | Native engine | JSON results |
| *FEP+* / *WaterMap* | Commercial | Proprietary GPU | Proprietary | GCMC MBAR / IST | Integrated | Proprietary |
| *csbrt* (this work) | MIT / OSS | CUDA adjacent-B REX | Permeable or active-mask | Ross-2017 + 1D GC-MBAR | OpenFE 1.10.0 (3 modes) | SHA-256 + Claimcheck |

**Table 2 | Adjudicated workflow adoption, analytical model, and permeable-versus-restrained GPU slice claims.** Each row reports live Claimcheck estimates, 95% intervals, verdicts, and registered targets; completed GPU slice rows (*SLICE_*) were registered after the data existed.

| Claim check | Cohort | Estimate [95% CI] verdict | Registered |
|---|---|---|---|
| *water_set* adoption | 8 targets | 8 of 8 [0.631, 1, p = 0.00781] agrees | 0.6 to 1 |
| collision-free seeds | 8 targets | 8 of 8 [0.631, 1, p = 0.00781] agrees | 0.6 to 1 |
| *crystal_retained* count | 8 targets | 8 of 8 [0.631, 1, p = 0.00781] agrees | 0.6 to 1 |
| *unseeded_dry* count | 8 targets | 0 molecules [0, 0] agrees | 0 molecules |
| adoption random draw | 8 targets | 0.217 [-0.641, 0.899, p = 0.599] unverifiable | 0 |
| analytical GCI recovery | 8 converged replica-exchange seeds | 8 of 8 [0.631, 1, p = 0.00781] agrees | 0.6 to 1 |
| 1D MBAR vs GCI parity | 8 converged replica-exchange seeds | 8 of 8 [0.631, 1, p = 0.00781] agrees | 0.6 to 1 |
| legacy single-sweep GCI | 8 replica-exchange seeds | 6 of 8 [0.349, 0.968, p = 0.289] unverifiable | 0.6 to 1 |
| zero ghost-wall bias | 8 OpenMM wall seeds | 8 of 8 [0.631, 1, p = 0.00781] agrees | 0.6 to 1 |
| campaign cell staging | 12 cells | 12 of 12 [0.735, 1, p = 0.000488] agrees | 0.7 to 1 |
| corrupted REX refused | 8 receipt fixtures | 8 of 8 [0.631, 1, p = 0.00781] agrees | 0.6 to 1 |
| clean REX accepted | 8 receipt fixtures | 0 of 8 [0, 0.369, p = 0.00781] agrees | 0 to 0.37 |
| Gaussian null contrast | 8 seeds | -0.162 kcal/mol [-0.385, 0.0633] agrees | -0.9 to 0.9 kcal/mol |
| *SLICE* receipt check | 15 tasks | 15 of 15 [0.782, 1, p = 0.000061] agrees | 0.75 to 1 |
| *SLICE* GPU-h cost | 15 tasks | 1.52 GPU-h [1.07, 1.99] agrees | 0.1 to 6 GPU-h |
| *SLICE* MD flux regime | 12 cells | 12 of 12 [0.735, 1, p = 0.000488] agrees | 0.7 to 1 |
| *SLICE* post-GCMC low-B | 12 cells | 10 of 12 [0.516, 0.979, p = 0.0386] unverifiable | 0.7 to 1 |
| *SLICE* single-seed MBAR | 12 cells | 10 of 12 [0.516, 0.979, p = 0.0386] unverifiable | 0.7 to 1 |
| *SLICE* Hsp90 monotone | 36 windows | 0.97 [0.911, 0.992, p = 0.0005] agrees | 0.85 to 1 |
| *SLICE* Hsp90 perm-rest | 36 windows | 0.177 waters [0.1, 0.26] agrees | 0 to 0.35 waters |
| *SLICE* Hsp90 shuffled | 36 windows | -0.000929 [-0.357, 0.376, p = 0.996] agrees | -0.55 to 0.55 |
| *SLICE* TAF1(2) groove | 36 windows | 3.01 waters [2.26, 3.75] agrees | 0.35 to 8 waters |

**Table 3 | Adjudicated single-target Hsp90 3RLP Stage-1 calibration, overlap rescue, and 193-task OpenFE Stage-2 RBFE claims.** Scored strictly on Hsp90 3RLP (*hsp90_kung*) without cross-target pooling.

| Hsp90 3RLP check | Cohort | Estimate [95% CI] verdict | Registered |
|---|---|---|---|
| multi-mode edge staging | 13 edges | 13 of 13 [0.753, 1, p = 0.000244] agrees | 0.7 to 1 |
| Loch S0 mean moves | 8 S0 runs | 470 [427, 509] agrees | at least 50 |
| Loch S0 runs >= 50 | 8 S0 runs | 8 of 8 [0.631, 1, p = 0.00781] agrees | 0.6 to 1 |
| Stage-1 slice accepted | 9 tasks | 9 of 9 [0.664, 1, p = 0.00391] agrees | 0.65 to 1 |
| Stage-1 (11 win) overlap | 9 tasks | 8 of 9 [0.518, 0.997, p = 0.0391] unverifiable | 0.65 to 1 |
| Stage-2 (22 win) rescue | 15 tasks | 15 of 15 [0.782, 1, p = 0.000061] agrees | 0.75 to 1 |
| overlap leg identity | 15 tasks | 1 [1, 1, p = 0.0005] agrees | 1 to 1 |
| overlap random control | 15 tasks | 0.321 [-0.265, 0.745, p = 0.236] agrees | -0.75 to 0.75 |
| corrupted OpenFE twin | 8 fixtures | 8 of 8 [0.631, 1, p = 0.00781] agrees | 0.6 to 1 |
| clean OpenFE twin | 8 fixtures | 0 of 8 [0, 0.369, p = 0.00781] agrees | 0 to 0.4 |
| *dewet_structural* dMAE | 6 edges | -0.959 kcal/mol [-1.47, -0.445, p = 0.067] agrees | at most 0 kcal/mol |
| all-edge *gcmc_seeded* | 13 edges | -0.544 kcal/mol [-1.72, 0.805, p = 0.444] unverifiable | at most 0 kcal/mol |
| all-edge *crystal* dMAE | 13 edges | -0.607 kcal/mol [-2.33, 1.05, p = 0.525] unverifiable | at most 0 kcal/mol |
| Spearman vs OpenFE 2024 | 13 edges | 0.0606 [-0.411, 0.516, p = 0.76] unverifiable | -0.2 to 0.8 |
| ligand MAE vs FEP+ 21-4 | 11 ligands | 0.388 kcal/mol [-0.0844, 1.04, p = 0.206] unverifiable | -0.5 to 0.5 kcal/mol |
| replicate pooled SE | 13 edges | 0.441 kcal/mol [0.37, 0.546] agrees | 0 to 1.5 kcal/mol |
| variance pool check | 13 edges | 0 (deterministic) refuted | 1 |
| self-copy MAE diff | 13 edges | 0 kcal/mol [0, 0, p = 1] agrees | 0 kcal/mol |
| heavy-atom baseline | 13 edges | 0.273 [-0.354, 0.721, p = 0.374] unverifiable | 0 |
| permuted exp control | 13 edges | 0.0303 [-0.565, 0.538, p = 0.922] unverifiable | 0 |

**Table 4 | Adjudicated mammalian CRY1 and CRY2 structure verification, crystallographic water selection, and coupled 36-window GCI claims.** Scored strictly per isoform without cross-target pooling.

| CRY1 or CRY2 check | Cohort | Estimate [95% CI] verdict | Registered |
|---|---|---|---|
| neutral charge readback | 24 verified crystal structures | 24 of 24 [0.858, 1, p = 1.19e-07] agrees | 0.8 to 1 |
| capped loop integrity | 24 verified crystal structures | 24 of 24 [0.858, 1, p = 1.19e-07] agrees | 0.8 to 1 |
| Ramachandran share | 24 verified crystal structures | 0.997 [0.996, 0.998] agrees | 0.9 to 1 |
| CRY2 NPT normality | 8 verified crystal structures | 8 of 8 [0.631, 1, p = 0.00781] agrees | 0.5 to 1 |
| CRY1 NPT normality | 15 verified crystal structures | 14 of 15 [0.681, 0.998, p = 0.000977] unverifiable | 0.7 to 1 |
| defective structure twin | 8 fixtures | 0 of 8 [0, 0.369, p = 0.00781] agrees | 0 to 0.45 |
| CRY1 and CRY2 REX | 8 cases | 8 of 8 [0.631, 1, p = 0.00781] agrees | 0.5 to 1 |
| broken REX refused | 8 cases | 0 of 8 [0, 0.369, p = 0.00781] agrees | 0 to 0.5 |
| CRY1 occ vs B-factor | 40 sites | -0.561 [-0.761, -0.285, p = 0.0005] agrees | -1 to -0.05 |
| CRY1 B-factor null | 40 sites | -0.276 [-0.554, 0.0488, p = 0.0905] agrees | -0.65 to 0.65 |
| CRY2 solute enclosure | 11 sites | 0.741 [0.216, 0.96, p = 0.014] agrees | -0.1 to 1 |
| CRY2 occ vs B-factor | 11 sites | 0.272 [-0.604, 0.831, p = 0.446] unverifiable | -1 to -0.05 |
| *CRY1_W01* monotone | 36 windows | 0.983 [0.951, 0.992, p = 0.0005] agrees | 0.9 to 1 |
| *CRY1_W01* MBAR residual | 36 windows | 0.249 waters [0.187, 0.323] refuted | 0 to 0.12 waters |
| *CRY1_W01* shuffled null | 36 windows | 0.129 [-0.27, 0.499, p = 0.447] agrees | -0.5 to 0.5 |
| *CRY2_W02* monotone | 36 windows | 0.968 [0.905, 0.988, p = 0.0005] agrees | 0.9 to 1 |
| *CRY2_W02* shuffled null | 36 windows | 0.242 [-0.104, 0.569, p = 0.163] unverifiable | -0.5 to 0.5 |
| *CRY2_W01* monotone | 36 windows | 0.96 [0.898, 0.982, p = 0.0005] unverifiable | 0.9 to 1 |
| *CRY2_W01* MBAR residual | 36 windows | 0.444 waters [0.342, 0.548] refuted | 0 to 0.12 waters |
| *CRY2_W01* shuffled null | 36 windows | 0.208 [-0.132, 0.514, p = 0.222] unverifiable | -0.5 to 0.5 |

## Extended Data legends

**Extended Data Fig. 1 | Stage-1 versus Stage-2 adjacent MBAR overlap and ring-breaking hydration rescue on Hsp90 3RLP.** Panel a compares 11-window Stage-1 diagnostic overlaps (open circles) against 22-window Stage-2 overlaps (filled triangles; dashed floor 0.03), rescuing *cmpd_9* to *cmpd_7* across 15 of 15 tasks against 0.75 to 1 (agrees). Panel b plots Stage-2 replicate predictions (error bars: formal MBAR standard errors) across all 3 hydration modes.

![Extended Data Fig. 1](/home/ben/code/projects/free-energy/csbrt-gcmc-fep/experiments/free-energy/hsp90_3rlp_interactions_and_gci_story/figures/checked_F08_stage1_vs_stage2_overlaps.png)
<!-- caption sidecar: /home/ben/code/projects/free-energy/csbrt-gcmc-fep/experiments/free-energy/hsp90_3rlp_interactions_and_gci_story/figures/checked_F08_stage1_vs_stage2_overlaps.commentary.md -->

**Extended Data Fig. 2 | Pocket stability and ligand-cavity packing across verified pH 7.0 mammalian CRY1 and CRY2 crystal structures.** Verified repository of 24 verified crystal structures equilibrated for 1.0 ns under CUDA NPT (blue circles CRY1 FAD, orange squares CRY2 FAD, green triangle CRY1 secondary site; no error bars on per-structure points). Charge neutrality holds in 24 of 24 verified crystal structures against 0.8 to 1 (agrees); Ramachandran allowed residue share averages 0.997 against 0.9 to 1 (agrees).

![Extended Data Fig. 2](/home/ben/code/shared/data/cry1_cry2_verified_structures/figures/verified_24_npt_rmsd_and_pocket_volume.png)
<!-- caption sidecar: /home/ben/code/shared/data/cry1_cry2_verified_structures/figures/verified_24_npt_rmsd_and_pocket_volume.commentary.md -->

**Extended Data Fig. 3 | Per-isoform non-labile crystallographic water selection across mammalian CRY1 and CRY2 FAD pockets.** Clustered crystallographic hydration sites scored separately on CRY1 (panel a, 40 sites) and CRY2 (panel b, 11 sites); blue circles clear all holo ligands by at least 2.8 Å, vermilion triangles clash; no error bars. On CRY1, occupancy tracks normalized B-factor at -0.561 against -1 to -0.05 (agrees).

![Extended Data Fig. 3](/home/ben/code/projects/free-energy/csbrt-gcmc-fep/experiments/free-energy/cry1_cry2_nonlabile_water_gci/figures/cry1_cry2_nonlabile_water_selection.png)
<!-- caption sidecar: /home/ben/code/projects/free-energy/csbrt-gcmc-fep/experiments/free-energy/cry1_cry2_nonlabile_water_gci/figures/cry1_cry2_nonlabile_water_selection.commentary.md -->

## Supplementary text

The generated ledger stage1_atoms/results/atoms.md and token table results/tokens.tsv record every upstream claim file, SHA-256 digest, and printed token value. A companion Journal of Open Source Software submission generated from the identical token dictionary sits in results/joss/paper.md, results/joss/paper.bib, and results/joss/paper.tex.

## Data and code availability

The *csbrt* package source code, conda environment specification (*environment.yml*), command-line entry points, and unit test suite reside in /home/ben/code/projects/free-energy/csbrt-gcmc-fep/csbrt under the MIT license. All upstream Claimcheck experiment directories, Snakemake workflows, and SHA-256 provenance digests read by this manuscript are listed in results/digests.tsv and results/tokens.tsv. External public repository hosting awaits project-owner release clearance.

## References

- Abel, Young, Farid et al. (2008). Role of the active-site solvent in the thermodynamics of Factor Xa ligand binding. Journal of the American Chemical Society. doi:10.1021/ja0771033
- Adams (1974). Chemical potential of hard-sphere fluids by Monte Carlo methods. Molecular Physics. doi:10.1080/00268977400102551
- Adams (1975). Grand canonical ensemble Monte Carlo for a Lennard-Jones fluid. Molecular Physics. doi:10.1080/00268977500100221
- Amaro, Åqvist, Bahar et al. (2025). The need to implement FAIR principles in biomolecular simulations. Nature Methods. doi:10.1038/s41592-025-02635-0
- Baumann, Horton, Henry et al. (2026). Large-scale collaborative assessment of binding free energy calculations for drug discovery using OpenFE. Journal of Chemical Information and Modeling. doi:10.1021/acs.jcim.6c00089
- Bruce Macdonald, Cave-Ayland, Ross et al. (2018). Ligand-sensitive water networks: grand canonical Monte Carlo in alchemical free energy calculations. Journal of Chemical Theory and Computation. doi:10.1021/acs.jctc.8b00614
- Chodera (2016). A simple method for automated equilibration detection in molecular simulations. Journal of Chemical Theory and Computation. doi:10.1021/acs.jctc.5b00784
- Clopper, Pearson (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. Biometrika. doi:10.1093/biomet/26.4.404
- Darby, Hopkins, Shimizu et al. (2019). Water networks can determine the affinity of ligand binding to proteins. Journal of the American Chemical Society. doi:10.1021/jacs.9b06275
- Deng, Roux (2008). Computation of binding free energy with molecular dynamics and grand canonical Monte Carlo simulations. Journal of Chemical Physics. doi:10.1063/1.2842080
- Eastman, Swails, Chodera et al. (2017). OpenMM 7: rapid development of high performance algorithms for molecular dynamics. PLOS Computational Biology. doi:10.1371/journal.pcbi.1005659
- Ge, Wych, Samways et al. (2022). Enhancing sampling of water rehydration on ligand binding: a comparison of techniques. Journal of Chemical Theory and Computation. doi:10.1021/acs.jctc.1c00590
- Gelb (2003). Monte Carlo simulations using sampling from an approximate potential. Journal of Chemical Physics. doi:10.1063/1.1563597
- Grossfield, Patrone, Roe et al. (2019). Best practices for quantification of uncertainty and sampling quality in molecular simulations. Living Journal of Computational Molecular Science. doi:10.33011/livecoms.1.1.5067
- Hahn, Bayly, Boby et al. (2022). Best practices for constructing, preparing, and evaluating protein-ligand binding affinity benchmarks. Living Journal of Computational Molecular Science. doi:10.33011/livecoms.4.1.1497
- Hatch, Corti, Kofke et al. (2025). Best practices for developing Monte Carlo methodologies in molecular simulations. Living Journal of Computational Molecular Science. doi:10.33011/livecoms.6.1.3289
- Hedges, Mey, Laughton et al. (2019). BioSimSpace: An interoperable Python framework for biomolecular simulation. Journal of Open Source Software. doi:10.21105/joss.01831
- Hedges, Melling, Woods et al. (2024). loch: CUDA and OpenCL accelerated grand canonical Monte Carlo water sampling for OpenMM and Sire. https://github.com/OpenBioSim/loch.
- Hopkins, Le Grand, Walker et al. (2015). Long-time-step molecular dynamics through hydrogen mass repartitioning. Journal of Chemical Theory and Computation. doi:10.1021/ct5010406
- Hui, de Groot (2026). GrandFEP: grand canonical / water-swap MC combined with REST2 and terminal-flip MC for buried-water RBFE. Journal of Chemical Theory and Computation. doi:10.1021/acs.jctc.6c00593
- Hénin, Lelièvre, Shirts et al. (2022). Enhanced sampling methods for molecular dynamics simulations. Living Journal of Computational Molecular Science. doi:10.33011/livecoms.4.1.1583
- Kung, Sinnema, Richardson et al. (2011). Design strategies to target crystallographic waters applied to the Hsp90 molecular chaperone. Bioorganic & Medicinal Chemistry Letters. doi:10.1016/j.bmcl.2011.04.130
- Melling, Samways, Ge et al. (2023). Enhanced grand canonical sampling of occluded water sites using nonequilibrium candidate Monte Carlo. Journal of Chemical Theory and Computation. doi:10.1021/acs.jctc.2c00823
- Mey, Allen, Bruce Macdonald et al. (2020). Best practices for alchemical free energy calculations. Living Journal of Computational Molecular Science. doi:10.33011/livecoms.2.1.18378
- Miller, Srivastava, Nagai et al. (2021). Structural differences in the FAD-binding pockets and lid loops of mammalian CRY1 and CRY2 for isoform-selective regulation. Proceedings of the National Academy of Sciences. doi:10.1073/pnas.2026191118
- Miller, Kesherwani, Chan et al. (2022). CRY2 isoform selectivity of a circadian clock modulator with antiglioblastoma efficacy. Proceedings of the National Academy of Sciences. doi:10.1073/pnas.2203936119
- Mölder, Jablonski, Letcher et al. (2021). Sustainable data analysis with Snakemake. F1000Research. doi:10.12688/f1000research.29032.2
- Ross, Bodnarchuk, Essex (2015). Enhancing water sampling in free energy calculations with grand canonical Monte Carlo. Journal of the American Chemical Society. doi:10.1021/jacs.5b07940
- Ross, Bruce Macdonald, Cave-Ayland et al. (2017). Replica-exchange and standard state binding free energies with grand canonical Monte Carlo. Journal of Chemical Theory and Computation. doi:10.1021/acs.jctc.7b00738
- Ross, Russell, Deng et al. (2020). Enhancing water sampling in free energy calculations with grand canonical Monte Carlo. Journal of Chemical Theory and Computation. doi:10.1021/acs.jctc.0c00660
- Ross, Lu, Scarabelli et al. (2023). The maximal and current accuracy of rigorous protein-ligand binding free energy calculations. Communications Chemistry. doi:10.1038/s42004-023-01019-9
- Samways, Bruce Macdonald, Essex (2020). grand: a Python module for grand canonical water sampling in OpenMM. Journal of Chemical Information and Modeling. doi:10.1021/acs.jcim.0c00648
- Shirts, Chodera (2008). Statistically optimal analysis of samples from multiple equilibrium states. Journal of Chemical Physics. doi:10.1063/1.2978177
- Wahl, Smieško (2019). Assessing the predictive power of relative binding free energy calculations for test cases involving displacement of binding site water molecules. Journal of Chemical Information and Modeling. doi:10.1021/acs.jcim.8b00826
- Wang, Wu, Deng et al. (2015). Accurate and reliable prediction of relative ligand binding potency in prospective drug discovery by way of a modern free-energy calculation protocol and force field. Journal of the American Chemical Society. doi:10.1021/ja512751q
- Woo, Dinner, Roux (2004). Grand canonical Monte Carlo simulations of water in protein environments. Journal of Chemical Physics. doi:10.1063/1.1784436
