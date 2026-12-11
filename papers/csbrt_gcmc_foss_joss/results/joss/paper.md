---
title: 'csbrt: Open-Source GPU Grand-Canonical Water Replica Exchange, Dual-Estimator Thermodynamics, and OpenFE Relative Free-Energy Preparation'
tags:
  - Python
  - molecular dynamics
  - grand canonical Monte Carlo
  - alchemical free energy
  - OpenMM
  - OpenFE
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

Occluded water networks shift protein-ligand binding affinities, yet conventional molecular dynamics traps buried waters behind steric barriers [@abel2008role; @darby2019water; @ross2015enhancing]. We present `csbrt` (version 0.1.0, MIT license), an open-source Python package for GPU grand-canonical water thermodynamics and alchemical preparation. The package connects Loch 2026.1.0 sampling [@hedges2024loch], coupled replica exchange in `gci_rex.py`, dual estimators in `gci_analyse.py`, and OpenFE 1.10.0 preparation in `prepare_fep.py` [@baumann2026openfe]. Across the public `water_set` benchmark [@ross2023maximal], `csbrt` validates hydration protocols on 8 of 8 targets (exact 95% CI 0.631 to 1, p = 0.00781; agrees) against 0.6 to 1. Deterministic 31-bit seed derivation produces collision-free streams across 8 of 8 targets (exact 95% CI 0.631 to 1, p = 0.00781; agrees) against 0.6 to 1.

# Statement of need

Computational chemists and structural biologists need two complementary grand-canonical capabilities on commodity CUDA GPUs [@ross2017replica; @ge2022enhancing; @hui2026grandfep]. First, Grand Canonical Integration (GCI) titrates water chemical potential across coupled states to measure cooperative pocket water transfer free energies [@ross2015enhancing; @ross2017replica]. Second, pre-perturbation grand-canonical Monte Carlo (GCMC) equilibrates buried hydration shells before launching relative binding free-energy (RBFE) calculations [@baumann2026openfe; @ross2020enhancing]. Without automated frame alignment, ghost-water filtering, and deterministic seed tracking, transferring GCMC coordinates into hybrid-topology RBFE introduces silent topology errors [@hahn2022best; @hatch2025best; @amaro2025fair].

# State of the field

Existing tools address separate parts of this workflow (Table 1). The `grand` module [@samways2020grand; @melling2023enhanced] provides open-source GCMC and GCI on OpenMM [@eastman2017openmm7], yet evaluates moves via host-coupled calls rather than batched CUDA kernels. Conversely, `loch` [@hedges2019biosimspace; @hedges2024loch] accelerates batched Gelb-PME [@gelb2003monte] GPU water moves, yet omits coupled replica exchange, active-mask walls, and 1D Grand-Canonical MBAR. Legacy `ProtoMS` [@ross2015enhancing; @brucemacdonald2018ligand] runs CPU Monte Carlo without GPU dynamics or OpenFE topologies. Modern `OpenFE` [@baumann2026openfe] runs GPU hybrid-topology RBFE without grand-canonical preparation, whereas `FEP+` and `WaterMap` [@abel2008role; @wang2015accurate; @ross2020enhancing] are proprietary. Rather than duplicating `loch` or `OpenFE`, `csbrt` wraps both unmodified packages into one audited pipeline.

| Package | License | Coupled GPU REX | Boundary mode | Estimator | RBFE handoff |
|---|---|---|---|---|---|
| `loch` | GPL / OSS | None | Unrestrained sphere | Raw occupancy | Manual |
| `grand` | MIT / OSS | Python OpenMM | Sphere or bulk | Ross-2015/2017 GCI | None built in |
| `ProtoMS` | GPL / OSS | CPU GCMC REX | Hard CPU sphere | Ross-2015/2017 GCI | CPU single-top |
| `OpenFE` | MIT / OSS | Alchemical HREX | Bulk NPT box | Alchemical MBAR | Native engine |
| `FEP+` / `WaterMap` | Commercial | Proprietary GPU | Proprietary | GCMC MBAR / IST | Integrated |
| `csbrt` (this work) | MIT / OSS | CUDA adjacent-B REX | Permeable or active-mask | Ross-2017 + 1D GC-MBAR | OpenFE 1.10.0 (3 modes) |

# Software design and mathematics

The `csbrt` CLI (`cli.py`) exposes modular commands (`csbrt-preprocess`, `csbrt-equilibrate`, `csbrt-gcmc`, `csbrt-gci-rex`, `csbrt-fep`, and `csbrt-analysis`) backed by SHA-256 receipts (Figure 1).

Coupled adjacent-Adams replica exchange runs in `gci_rex.py`. At temperature $T$ (300.0 K, $k_{\mathrm{B}}T =$ 0.596 kcal/mol) and sphere volume $V_{0} = (4/3)\pi R^{3}$, trials follow the Adams parameter [@adams1974chemical; @adams1975grand] $B = \mu / k_{\mathrm{B}}T + \ln(V_{0} / V^{\circ})$. Here $V^{\circ}$ equals 30.345 cubic Å and bulk TIP3P $\mu_{\mathrm{hyd}}$ equals -6.09 kcal/mol. Parallel walkers across $B_{0} < \dots < B_{M-1}$ execute 64 alternating Metropolis swap sweeps per cycle using $p_{\mathrm{acc}} = \min(1, \exp[(N_{\mathrm{tot},i} - N_{\mathrm{tot},j})(B_j - B_i)])$. Persistent GPU context multiplexing (`--max-active-contexts`, default 4) caps VRAM below 3 GiB on 60,000-atom receptors.

A proxy wrapper corrects Loch empty-sphere proposal asymmetry. At $N =$ 0, `loch` proposes insertions with probability 1 instead of 0.5, biasing $N \ge 1$ states by -0.413 kcal/mol at 300.0 K. Without modifying installed `loch`, `apply_n0_hastings_symmetry_mask` masks seeded virtual-deletion slots at $N =$ 0 to restore exact detailed balance [@hatch2025best].

Under `--boundary-mode restrained`, `gci_rex.py` separates `outer_bulk` and `inner_cavity` waters. An outer harmonic wall ($k_{\mathrm{wall}} =$ 191.20 kcal/(mol Å²)) blocks bulk ghost poisoning. Inner potential $u_{\mathrm{in}}(r) = 0.5 k_{\mathrm{wall}} g_{\mathrm{active}} \max(0, r - r_{\mathrm{in}})^{2}$ confines active waters ($g_{\mathrm{active}} =$ 1) with zero ghost force ($g_{\mathrm{active}} =$ 0), preserving $H_{\mathrm{MD}} = H_{\mathrm{GCMC}}$. Using 64-point Gauss-Legendre quadrature over margin 0.36 Å (20 kT barrier), `calibrate_effective_inner_radius` enforces $V_{\mathrm{eff}}(r_{\mathrm{in}}) = V_{0}$.

In `gci_analyse.py`, Chodera equilibration [@chodera2016simple], Grossfield autocorrelation [@grossfield2019uncertainty], and Ross-2017 transfer integration [@ross2017replica] pair with 1D Grand-Canonical MBAR [@shirts2008statistically; @henin2022enhanced] on $u_l(X,N) - u_k(X,N) = -N(B_l - B_k)$. For RBFE, `prepare_fep.py` aligns GCMC frames and hands physical waters within 10.0 Å to OpenFE 1.10.0 (`unseeded_dry`, `crystal_retained`, `gcmc_seeded`), refusing unmasked `gcmc_active`.

![Figure 1: **Architecture and coupled thermodynamic modules of the csbrt open-source package.** Conceptual software schematic connecting receptor preparation, Loch CUDA grand-canonical equilibration, coupled adjacent-Adams replica-exchange titration (*gci_rex.py*), dual Ross-2017 and 1D Grand-Canonical MBAR estimators (*gci_analyse.py*), and OpenFE 1.10.0 hybrid-topology relative binding free-energy execution (*prepare_fep.py* and *run_fep_leg.py*). Solid boxes denote validated modules; no empirical data or error bars are plotted.](figures/F1.png)

# Empirical validation

Every validation measurement arrives at build time from adjudicated Claimcheck `results/claims.json` ledgers [@molder2021snakemake; @clopper1934use] without cross-target pooling.

Across 36 windows (Figure 2), continuous GCI recovers analytical triad free energies within 0.08 kcal/mol on 8 of 8 converged replica-exchange seeds (exact 95% CI 0.631 to 1, p = 0.00781; agrees) against 0.6 to 1. Independent 1D Grand-Canonical MBAR matches continuous GCI within 0.05 kcal/mol across 8 of 8 converged replica-exchange seeds (exact 95% CI 0.631 to 1, p = 0.00781; agrees) against 0.6 to 1. OpenMM Reference checks confirm zero ghost-water wall bias across 8 of 8 OpenMM wall seeds (exact 95% CI 0.631 to 1, p = 0.00781; agrees) against 0.6 to 1.

Across completed 36-window GPU runs (registered after the data existed), all tasks pass receipt checks in 15 of 15 tasks (exact 95% CI 0.782 to 1, p = 0.000061; agrees) against 0.75 to 1. Reconciled GPU cost averages 1.52 GPU-h (95% CI 1.07 to 1.99, 15 tasks; agrees) against 0.1 to 6 GPU-h. Low-Adams MD flux separates boundary regimes in 12 of 12 cells (exact 95% CI 0.735 to 1, p = 0.000488; agrees) against 0.7 to 1. Enclosed Hsp90 3RLP [@kung2011design] yields monotone adsorption at 0.97 (95% CI 0.911 to 0.992, 36 windows, p = 0.0005, R² = 0.941; agrees) against 0.85 to 1 and matches restrained occupancy within 0.177 waters (95% CI 0.1 to 0.26, 36 windows; agrees) against 0 to 0.35 waters. Open TAF1(2) 5I1Q groove occupancy diverges by 3.01 waters (95% CI 2.26 to 3.75, 36 windows; agrees) against 0.35 to 8 waters, while full 8-seed replicates remain running.

On Hsp90 3RLP (Figure 3), upgrading `cmpd_9` to `cmpd_7` to 22 windows rescues overlap above 0.03 [@mey2020best] on 15 of 15 tasks (exact 95% CI 0.782 to 1, p = 0.000061; agrees) against 0.75 to 1. Across 193 accepted Stage-2 tasks (5 replicates at 5.0 ns per window), `gcmc_seeded` achieves pooled standard error 0.441 kcal/mol (95% CI 0.37 to 0.546, 13 edges; agrees) against 0 to 1.5 kcal/mol. On `dewet_structural` edges, `gcmc_seeded` lowers MAE versus `unseeded_dry` by -0.959 kcal/mol (95% CI -1.47 to -0.445, 6 edges, p = 0.067; agrees) against at most 0 kcal/mol. Across all 13 edges, trapped pre-seeded water on triad-expulsion edge `cmpd_13` to `cmpd_17` leaves overall MAE difference at -0.544 kcal/mol (95% CI -1.72 to 0.805, 13 edges, p = 0.444; unverifiable) against at most 0 kcal/mol.

Across pH 7.0 mammalian CRY1 and CRY2 structures [@miller2021structural; @miller2022cry2], neutral-charge readback passes on 24 of 24 verified crystal structures (exact 95% CI 0.858 to 1, p = 1.19e-07; agrees) against 0.8 to 1. Backbone loop-gap capping passes across 24 of 24 verified crystal structures (exact 95% CI 0.858 to 1, p = 1.19e-07; agrees) against 0.8 to 1. Coupled 36-window titrations (21.6 ns per site) yield monotone isotherms on CRY1 `CRY1_W01` at 0.983 (95% CI 0.951 to 0.992, 36 windows, p = 0.0005, R² = 0.966; agrees) against 0.9 to 1. Conserved CRY2 `CRY2_W02` achieves monotone adsorption at 0.968 (95% CI 0.905 to 0.988, 36 windows, p = 0.0005, R² = 0.937; agrees) against 0.9 to 1, while CRY2 `CRY2_W01` reads 0.96 (95% CI 0.898 to 0.982, 36 windows, p = 0.0005, R² = 0.921; unverifiable) against 0.9 to 1. Single-replicate MBAR residual reads 0.249 waters (95% CI 0.187 to 0.323, 36 windows; refuted) on `CRY1_W01` against 0 to 0.12 waters. On `CRY2_W01`, MBAR residual reads 0.444 waters (95% CI 0.342 to 0.548, 36 windows; refuted) against 0 to 0.12 waters, motivating multi-seed replicates.

![Figure 2: **Analytical cooperative water-network recovery and active-mask boundary-wall verification.** Panel a: synthetic cooperative network across 36 Adams windows (8 converged replica-exchange seeds). Points show seed-mean occupancy; error bars show 95% Student-t intervals; blue circles mark intact triad, vermilion squares mark displaced site. Partition recovery passes in 8 of 8 converged replica-exchange seeds against 0.6 to 1 (agrees); dual-estimator parity passes in 8 of 8 converged replica-exchange seeds against 0.6 to 1 (agrees). Panel b: OpenMM Reference radial potential around a 4.0 Å sphere (8 OpenMM wall seeds); blue circles outer wall, vermilion squares active wall, green dots ghost wall (8 of 8 OpenMM wall seeds against 0.6 to 1, agrees).](figures/F2.png)

![Figure 3: **Single-engine OpenFE Stage-2 relative binding free-energy predictions across Hsp90 3RLP hydration modes.** Human Hsp90 3RLP (*hsp90_kung*), 13 edges (5 replicates at 5.0 ns per window; 193 accepted tasks). One point is one edge replicate-mean prediction against experiment: grey circles *unseeded_dry*, blue squares *crystal_retained*, red triangles *gcmc_seeded*, dashed diagonal y = x; no error bars on overview means. On *dewet_structural* edges, *gcmc_seeded* changes MAE by -0.959 kcal/mol against at most 0 kcal/mol (agrees); across all edges the difference is -0.544 kcal/mol against at most 0 kcal/mol (unverifiable).](figures/F5.png)

# AI usage disclosure

Agentic AI coding assistants assisted with workflow scripting, unit-test generation, and ASD-STE100 manuscript templating under human scientific supervision. Every numerical value, statistical interval, and verdict is verified deterministically through Snakemake and Claimcheck (`results/claims.json`) against raw simulation outputs.

# References
