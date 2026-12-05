# Mammalian Circadian Cryptochrome (CRY1 vs CRY2) Selectivity: Verbatim Literature Compendium & Structural Census

This compendium documents the primary structural, biophysical, medicinal-chemistry, and mutagenesis evidence underlying **`T005_cryptochrome_isoform_selectivity`**. Every verbatim quote in Section 4 (`Q01` through `Q34`) has been verified as an exact character-for-character substring against PubMed Central full-text XML depositions, and every crystallographic coordinate or torsion angle in Sections 1 and 2 traces directly to atomic records across all `24` mammalian circadian cryptochrome entries (`36` chains) in the RCSB Protein Data Bank.

> **Adjudication note (`claimcheck.scrutiny`)**: Recomputed point estimates, bootstrap / Clopper-Pearson / sign-test 95% confidence intervals, and referee verdicts (`agrees`, `refuted`, `unverifiable`) live exclusively in `results/claims.json` and `results/dashboard.html`.

---

## 1. Residue-Numbering Concordance Across Mouse and Human Isoforms (`P97784`, `Q16526`, `Q9R194`, `Q49AN0`)

Mammalian cryptochromes share high sequence conservation across their photolyase homology regions (PHRs), yet routine homology modeling between mouse crystal structures and human screening targets can introduce a subtle **`+1` off-by-one residue-numbering error** on human CRY2 if N-terminal leader lengths are not aligned explicitly:

- **Mouse Isoform 1 (`Mus musculus` `Cry1`, UniProt `P97784`, `14` RCSB PDB entries / `19` CRY chains)**: Defines the reference mammalian CRY1 numbering (`+0` shift). The gatekeeper-to-lid motif spans `391-SINAGSWMWLSCSSFFQQFFHC-412`, placing the gatekeeper tryptophan at **`W399`** (`L400`), the auxiliary-boundary histidine at **`H355`**, and the 8-residue lid loop at **`F405`–`C412`** (where **`Q407`** forms an N–H aryl / H-bond interaction with `W399` `"out"`).
- **Human Isoform 1 (`Homo sapiens` `CRY1`, UniProt `Q16526`, `0` experimental PDB entries as of December 2026)**: Shares **`+0` residue offset** relative to mouse `P97784` (~96% overall PHR sequence identity and `17/17` identity across all FAD-pocket contact residues), preserving `391-SINAGSWMWLSCSSFFQQFFHC-412` (`W399`, `H355`, `F405`–`C412`, `Q407`).
- **Mouse Isoform 2 (`Mus musculus` `Cry2`, UniProt `Q9R194`, 592 aa, `10` RCSB PDB entries / `17` CRY chains)**: Carries a `20`-residue N-terminal leader (`1-MAAAAVVAATVPAQSMGADG-20`), shifting all aligned PHR residues by **`+18`** relative to CRY1: `409-SVNAGSWMWLSCSAFFQQFFHC-430`, placing the gatekeeper tryptophan at **`W417`** (`L418`), the auxiliary-boundary histidine at **`H373`**, the pre-lid sulfur–$\pi$ partner at **`C420`**, the pre-lid hinge at **`A422`**, and the lid loop at **`F423`–`C430`** (where **`F424`** $\pi$-stacks with `W417` `"in"`).
- **Human Isoform 2 (`Homo sapiens` `CRY2`, canonical 593-aa isoform UniProt `Q49AN0` / `Q49AN0-1` / `NP_066940.1`, `0` experimental PDB entries as of December 2026)**: Carries a **`21`-residue** N-terminal leader (`1-MAATVATAAAVAPAPAPGTDS-21`) — one residue longer than mouse `Q9R194` — shifting all aligned PHR residues by **`+19`** relative to CRY1 (**`+1` relative to mouse CRY2**). Consequently, the canonical human CRY2 gatekeeper motif is `410-SVNAGSWMWLSCSAFFQQFFHC-431`, placing the gatekeeper at **`W418`–`L419`** (**not** `W419`, which is `Leu419`), the auxiliary-boundary histidine at **`H374`**, the sulfur–$\pi$ cysteine at **`C421`**, the pre-lid hinge at **`A423`**, and the lid-loop phenylalanines at **`F424`** and **`F425`**.

### 1.1 Ortholog Offset Summary

| Ortholog / Isoform | UniProt | Length (aa) | Experimental PDB Entries (`Chains`) | N-Terminal Leader | Shift vs `mCRY1` | Gatekeeper `W-L` | Aux Boundary `His` | Pre-Lid `Cys` / Hinge | Lid Loop (`8` aa) | Gatekeeper-Contacting Lid Residue |
|---|---|---|---|---|---|---|---|---|---|---|
| Mouse CRY1 (`Cry1`) | `P97784` | 606 | `14` (`19`) | `2`-aa shorter than `mCRY2` PHR start | `+0` | `W399`–`L400` | `H355` | `C402` / `S404` | `405-FFQQFFHC-412` | `Q407` (N–H aryl / H-bond to `W399` `"out"`) |
| Human CRY1 (`CRY1`) | `Q16526` | 586 | `0` (`0`) | Identical PHR register to `P97784` | `+0` | `W399`–`L400` | `H355` | `C402` / `S404` | `405-FFQQFFHC-412` | `Q407` |
| Mouse CRY2 (`Cry2`) | `Q9R194` | 592 | `10` (`17`) | `1-MAAAAVVAATVPAQSMGADG-20` (`20` aa) | `+18` | `W417`–`L418` | `H373` | `C420` / `A422` | `423-FFQQFFHC-430` | `F424` ($\pi$–$\pi$ stack to `W417` `"in"` + S–$\pi$ to `C420`) |
| Human CRY2 (`CRY2`) | `Q49AN0` | 593 | `0` (`0`) | `1-MAATVATAAAVAPAPAPGTDS-21` (`21` aa) | `+19` (`+1` vs `mCRY2`) | `W418`–`L419` | `H374` | `C421` / `A423` | `424-FFQQFFHC-431` | `F425` (aligned to mouse `F424`) |

### 1.2 Residue-by-Residue Alignment Across the FAD Pocket (`17` aa), Pre-Lid Connector (`4` aa), and Lid Loop (`8` aa)

Across the `17` core FAD-pocket residues (`P01`–`P17` in `tutorials/data/cryptochrome_pocket_vs_lid_7d0m_7d0n.csv`), **`16` of `17` (`94.12%`) are sequence-identical** between CRY1 and CRY2 (sole conservative substitution: `I392` in CRY1 vs `V410` in mouse CRY2 / `V411` in human CRY2; flanking H-bond donor `D387` / `D405` / `D406` is also 100% conserved). Remarkably, the `8`-residue lid loop (`FFQQFFHC`, `L01`–`L08`) is **`8/8` (`100%`) sequence-identical**, whereas the immediately preceding pre-lid hinge diverges (`S404` in mouse/human CRY1 vs `A422` in mouse CRY2 / `A423` in human CRY2). Between unrestrained reference structures `7D0M` (mouse CRY1, global PHR $\mathrm{C}_\alpha$ reference) and `7D0N` (mouse CRY2 apo, global PHR $\mathrm{C}_\alpha$ RMSD `1.578` Å), the `17` FAD-pocket $\mathrm{C}_\alpha$ atoms remain tightly aligned (mean displacement `0.775` Å, spanning from `0.378` Å to `1.845` Å), whereas the sequence-identical lid loop undergoes an ~180° main-chain flip (mean $\mathrm{C}_\alpha$ displacement `2.543` Å, spanning from `0.885` Å to `3.651` Å, with `F406`/`F424` side-chain RMSD reaching `10.388` Å).

| Site ID | Structural Subregion | Mouse CRY1 (`P97784` / `7D0M`) | Human CRY1 (`Q16526`) | Mouse CRY2 (`Q9R194` / `7D0N`) | Human CRY2 (`Q49AN0`) | CRY1 vs CRY2 Identical? | `7D0M` vs `7D0N` $\mathrm{C}_\alpha$ Shift (Å) | `7D0M` vs `7D0N` Side-Chain RMSD (Å) |
|---|---|---|---|---|---|---|---|---|
| `P01_Q289` | FAD pocket — Affinity region | `Q289` | `Q289` | `Q307` | `Q308` | Yes | `1.845` | `1.930` |
| `P02_W292` | FAD pocket — Hydrophobic region 1 ($\chi_1$ trans in CRY1 vs $-65^\circ$ in CRY2 MD) | `W292` | `W292` | `W310` | `W311` | Yes | `1.303` | `1.564` |
| `P03_R293` | FAD pocket — Upper pocket / flexible | `R293` | `R293` | `R311` | `R312` | Yes | `0.834` | `1.261` |
| `P04_F296` | FAD pocket — Hydrophobic region 1 / auxiliary wall | `F296` | `F296` | `F314` | `F315` | Yes | `0.577` | `0.852` |
| `P05_H355` | FAD pocket — Affinity / auxiliary boundary His | `H355` | `H355` | `H373` | `H374` | Yes | `1.029` | `4.919` |
| `P06_R358` | FAD pocket — Hydrophobic region 2 (FBXL3 `W428` salt-bridge / H-bond) | `R358` | `R358` | `R376` | `R377` | Yes | `0.558` | `0.673` |
| `P07_H359` | FAD pocket — Affinity region (H-bond donor/acceptor, dual H-bond to `TH401`) | `H359` | `H359` | `H377` | `H378` | Yes | `0.647` | `2.211` |
| `P08_A362` | FAD pocket — Hydrophobic region 2 | `A362` | `A362` | `A380` | `A381` | Yes | `0.574` | `0.527` |
| `P09_F381` | FAD pocket — Hydrophobic region 2 | `F381` | `F381` | `F399` | `F400` | Yes | `0.631` | `0.619` |
| `P10_L385` | FAD pocket — Hydrophobic region 2 | `L385` | `L385` | `L403` | `L404` | Yes | `0.901` | `0.825` |
| `P11_A388` | FAD pocket — Hydrophobic region 2 | `A388` | `A388` | `A406` | `A407` | Yes | `0.880` | `1.125` |
| `P12_I392` | **FAD pocket — Hydrophobic region 2 (sole CRY1/CRY2 variant)** | **`I392`** | **`I392`** | **`V410`** | **`V411`** | **No (`I` vs `V`)** | `0.573` | `2.110` |
| `P13_N393` | FAD pocket — Affinity / linker C–H H-bond (`N393D` abolishes `KL001` pull-down) | `N393` | `N393` | `N411` | `N412` | Yes | `0.409` | `0.427` |
| `P14_S396` | FAD pocket — Affinity region (canonical H-bond in almost all ligand complexes) | `S396` | `S396` | `S414` | `S415` | Yes | `0.727` | `0.886` |
| `P15_W397` | FAD pocket — Hydrophobic region 2 | `W397` | `W397` | `W415` | `W416` | Yes | `0.378` | `0.254` |
| `P16_W399` | **FAD pocket — Hydrophobic region 1 (Gatekeeper Trp: `"out"` vs `"in"`)** | **`W399`** | **`W399`** | **`W417`** | **`W418`** | **Yes** | `0.683` | **`3.288`** |
| `P17_L400` | FAD pocket — Hydrophobic region 1 | `L400` | `L400` | `L418` | `L419` | Yes | `0.623` | `2.631` |
| *Connector* | Pre-lid auxiliary wall | `S401` | `S401` | `S419` | `S420` | Yes | `0.286` | `0.376` |
| *Connector* | Pre-lid sulfur–$\pi$ partner (`W417`–`F424`–`C420` triad in CRY2) | `C402` | `C402` | `C420` | `C421` | Yes | `0.784` | `1.304` |
| *Connector* | Pre-lid auxiliary wall | `S403` | `S403` | `S421` | `S422` | Yes | `0.413` | `0.373` |
| *Connector* | **Pre-lid auxiliary-pocket hinge (divergent Ser vs Ala)** | **`S404`** | **`S404`** | **`A422`** | **`A423`** | **No (`S` vs `A`)** | `0.713` | `0.590` |
| `L01_F405` | Lid loop (occupies auxiliary pocket in `CRY1-apo`/`KL101`; ejected by `TH303`/`TH129`) | `F405` | `F405` | `F423` | `F424` | Yes | `0.885` | `0.573` |
| `L02_F406` | **Lid loop ($\pi$-stacks with `W417` `"in"` in CRY2; ~180° flip vs CRY1)** | **`F406`** | **`F406`** | **`F424`** | **`F425`** | **Yes** | **`3.651`** | **`10.388`** |
| `L03_Q407` | **Lid loop (N–H aryl / H-bond to `W399` `"out"` in CRY1; `Q407A` inverts selectivity)** | **`Q407`** | **`Q407`** | **`Q425`** | **`Q426`** | **Yes** | `2.146` | `4.783` |
| `L04_Q408` | Lid loop | `Q408` | `Q408` | `Q426` | `Q427` | Yes | `2.901` | `4.697` |
| `L05_F409` | Lid loop (interacts with benzoyl group of `TH303`/`TH129` after lid rearrangement) | `F409` | `F409` | `F427` | `F428` | Yes | `2.217` | `4.142` |
| `L06_F410` | Lid loop | `F410` | `F410` | `F428` | `F429` | Yes | `3.161` | `5.849` |
| `L07_H411` | Lid loop | `H411` | `H411` | `H429` | `H430` | Yes | `2.859` | `7.374` |
| `L08_C412` | Lid loop C-terminus | `C412` | `C412` | `C430` | `C431` | Yes | `2.524` | `4.275` |

---

## 2. Complete 24-Structure / 36-Chain Mammalian Cryptochrome RCSB PDB Census

As of December 2026, the RCSB PDB holds exactly **`24` mammalian circadian cryptochrome structures** comprising **`36` CRY chains**: `14` mouse CRY1 (`P97784`) entries (`19` chains) and `10` mouse CRY2 (`Q9R194`) entries (`17` chains), stored in `tutorials/data/cryptochrome_rcsb_chains.csv`. Across all `36` chains, the gatekeeper tryptophan (`W399` in CRY1, `W417` in CRY2) populates three resolved rotamer basins plus one truncated chain:

- **`out` (`13` chains)**: $\chi_2$ spans from `-78.82`° to `-58.13`° (mean `-69.18`°), observed in unrestrained apo CRY1 (`5T5X`, `6KX4`, `7D0M`), CRY1-selective non-benzophenone complexes (`6KX6` `KL101`, `6LUE` `KL201`), pan-CRY complexes on CRY1 (`6KX5` `KL044`, `7DLI` chain `A` `(R)-KL001`), and CRY2 complexes where endogenous FAD (`4I6G`), `FBXL3` tail `W428` (`4I6J`), or early crystal packing (`4I6E`) occupies or perturbs the pocket.
- **`in` (`19` chains)**: $\chi_2$ spans from `+54.46`° to `+95.32`° (mean `+76.36`°, separated by `145.54`° from `out`), observed in unrestrained apo CRY2 (`7D0N`), all CRY2-selective modulator complexes (`6KX8` and `7EJ9` `TH301`, `7V8Z` `SHP656`, `7V8Y` `SHP1703`, plus `6KX7` where `TH301` forces CRY1 `W399` from `out` to `in`), `4MLP` (`KL001` on CRY2), `7WVA` (`TH401` on CRY1), PER2-CBD complexes (`4CT0`, `4U8H`, `6OF7`), and crystal-packed CRY1 chains (`4K0R`, `7DLI` chain `C`).
- **`auxiliary_pocket` (`3` chains)**: $\chi_1$ spans from `-102.13`° to `-99.51`° and $\chi_2$ spans from `-116.38`° to `-114.95`°, uniquely induced by the steric bulk of benzophenone CRY1-PHR-selective activators `TH129` (`7D19` chains `A, B`) and `TH303` (`7D1C` chain `A`), which eject `W399` ~6 Å into the auxiliary pocket and displace lid-loop `F405`.
- **`disordered_truncated` (`1` chain)**: `7DLI` chain `B` (`W399` side chain truncated at $\mathrm{C}_\beta$ in crystallographic coordinates).

### 2.1 The 24 Mammalian Cryptochrome PDB Structures

| PDB ID | Isoform (`UniProt`) | CRY Chains (`n`) | Bound Ligand (`comp_id`) | Selectivity Class | Res. (Å) / $R_{\text{free}}$ | Gatekeeper State(s) & $\chi_2$ (deg) | Crystallographic Context & Primary Citation |
|---|---|---|---|---|---|---|---|
| `4K0R` | mCRY1 (`P97784`) | `A` (`1`) | `APO` (`APO`) | `none` | `2.65` / `0.2598` | `W399` `in` (`+58.39`°) | Crystal packing near lid loop flips `W399` to `in`-like rotamer (PMID `23746849`, DOI `10.1016/j.cell.2013.05.011`) |
| `4CT0` | mCRY1 (`P97784`) | `A` (`1`) | `APO` + mPER2 CBD (`APO`) | `none` | `2.45` / `0.2331` | `W399` `in` (`+61.00`°) | Bound to mPER2 CBD; PER2 restructures lid loop and stabilizes `W399` `in`/`middle` (PMID `24855952`, DOI `10.1016/J.CELL.2014.03.057`) |
| `5T5X` | mCRY1 (`P97784`) | `A` (`1`) | `APO` (`APO`) | `none` | `1.84` / `0.2317` | `W399` `out` (`-73.10`°) | High-resolution $P1$ apo mCRY1; `W399` `out` H-bonded to `Q407` (PMID `28143926`, DOI `10.1073/pnas.1615310114`) |
| `6KX4` | mCRY1 (`P97784`) | `A` (`1`) | `APO` (`APO`) | `none` | `2.00` / `0.2304` | `W399` `out` (`-75.01`°) | $P1$ apo mCRY1; `W399` `out` interacting with `Q407` (PMID `32231341`, DOI `10.1038/s41589-020-0505-1`) |
| `6KX5` | mCRY1 (`P97784`) | `A` (`1`) | `KL044` (`DYR`) | `pan-CRY` | `2.00` / `0.2303` | `W399` `out` (`-69.76`°) | Potent carbazole activator; fits intrinsic `W399` `out` (PMID `32231341`, DOI `10.1038/s41589-020-0505-1`) |
| `6KX6` | mCRY1 (`P97784`) | `A, B` (`2`) | `KL101` (`DYU`) | `CRY1-selective` | `2.00` / `0.2494` | `W399` `out` (`-60.56`°, `-58.13`°) | Phenylpyrazole CRY1-selective stabilizer; preserves intrinsic `W399` `out` (PMID `32231341`, DOI `10.1038/s41589-020-0505-1`) |
| `6KX7` | mCRY1 (`P97784`) | `A` (`1`) | `TH301` (`DYX`) | `CRY2-selective` | `2.10` / `0.2293` | `W399` `in` (`+81.60`°) | CRY2-selective phenylpyrazole soaked/co-crystallized with CRY1; forces `W399` from `out` to `in` (PMID `32231341`, DOI `10.1038/s41589-020-0505-1`) |
| `6LUE` | mCRY1 (`P97784`) | `A, B` (`2`) | `KL201` (`EUL`) | `CRY1-selective` | `2.10` / `0.2556` | `W399` `out` (`-68.28`°, `-63.49`°) | Thienopyrimidine CRY1-selective stabilizer; binds upside-down in `W399` `out` pocket (PMID `32502390`, DOI `10.1016/j.chembiol.2020.05.008`) |
| `6OF7` | mCRY1 (`P97784`) | `A` (`1`) | `APO` + hPER2 CBD (`APO`) | `none` | `3.11` / `0.2617` | `W399` `in` (`+59.68`°) | Bound to hPER2 CBD; PER2 restructures lid loop and stabilizes `W399` `in` (PMID `32101164`, DOI `10.7554/eLife.55275`) |
| `7D0M` | mCRY1 (`P97784`) | `A` (`1`) | `PG4` (`PG4`) | `none` | `1.95` / `0.2104` | `W399` `out` (`-78.82`°) | Intrinsic reference mCRY1 (lid loop unrestrained); `W399` `out` + `Q407` N–H aryl / H-bond (PMID `34172584`, DOI `10.1073/pnas.2026191118`) |
| `7D19` | mCRY1 (`P97784`) | `A, B` (`2`) | `TH129` (`GOC`) | `CRY1-selective` | `2.35` / `0.2301` | `W399` `auxiliary_pocket` (`-115.73`°, `-114.95`°) | Benzophenone CRY1-PHR-selective activator; ejects `W399` into auxiliary pocket, displacing `F405` (PMID `33464888`, DOI `10.1021/jacs.0c12280`) |
| `7D1C` | mCRY1 (`P97784`) | `A` (`1`) | `TH303` (`GOF`) | `CRY1-selective` | `1.91` / `0.2177` | `W399` `auxiliary_pocket` (`-116.38`°) | Benzophenone CRY1-PHR-selective activator; ejects `W399` into auxiliary pocket, `F409` contacts benzoyl (PMID `33464888`, DOI `10.1021/jacs.0c12280`) |
| `7DLI` | mCRY1 (`P97784`) | `A, B, C` (`3`) | `(R)-KL001` (`H8X`) | `pan-CRY` | `2.20` / `0.2299` | Ch `A`: `out` (`-65.13`°); Ch `B`: `disordered_truncated`; Ch `C`: `in` (`+59.27`°) | `(R)-KL001` in mCRY1; least-packed chain `A` keeps intrinsic `W399` `out`, chain `C` crystal-packed `in` (PMID `34172584`, DOI `10.1073/pnas.2026191118`) |
| `7WVA` | mCRY1 (`P97784`) | `A` (`1`) | `TH401` (`6I3`) | `pan-CRY (CRY2-leaning)` | `2.05` / `0.2204` | `W399` `in` (`+57.87`°) | Methylbenzimidazole activator; lacks `S396` H-bond, forms dual `H359` H-bonds, induces `W399` `in` (PMID `36226040`, DOI `10.12688/f1000research.124658.2`) |
| `4I6E` | mCRY2 (`Q9R194`) | `A` (`1`) | `APO` (`APO`) | `none` | `2.70` / `0.2871` | `W417` `out` (`-73.77`°) | Early $P4_3$ mCRY2 apo; crystal-packing contacts near lid loop place `W417` in `out` rotamer (PMID `23503662`, DOI `10.1038/nature11964`) |
| `4I6G` | mCRY2 (`Q9R194`) | `A, B` (`2`) | `FAD` (`FAD`) | `endogenous_cofactor` | `2.20` / `0.2384` | `W417` `out` (`-69.25`°, `-72.90`°) | Endogenous `FAD` cofactor (`53` heavy atoms) bound; adenine/ribityl occupies pocket with `W417` `out` (PMID `23503662`, DOI `10.1038/nature11964`) |
| `4I6J` | mCRY2 (`Q9R194`) | `A` (`1`) | `FBXL3_TAIL` (`APO`) | `none` | `2.70` / `0.2653` | `W417` `out` (`-71.19`°) | $\mathrm{SCF}^{\text{FBXL3}}$–SKP1 E3 ligase complex; `FBXL3` C-terminal `W428` inserts into FAD pocket with `W417` `out` (PMID `23503662`, DOI `10.1038/nature11964`) |
| `4MLP` | mCRY2 (`Q9R194`) | `A, B, C, D` (`4`) | `KL001` (`2CX`) | `pan-CRY` | `1.943` / `0.2167` | `W417` `in` (`+86.22`°, `+90.78`°, `+85.01`°, `+95.32`°) | `KL001` deposited as `(S)`-isomer `2CX` (re-refined as active `(R)`-form in PMID `34172584`); retains `W417` `in` (PMID `24080726`, DOI `10.1038/cr.2013.136`) |
| `4U8H` | mCRY2 (`Q9R194`) | `A, C` (`2`) | `APO` + mPER2 CBD (`APO`) | `none` | `2.798` / `0.2778` | `W417` `in` (`+54.46`°, `+63.05`°) | Bound to mPER2 CBD; `W417` `in`/`middle` (PMID `25127877`, DOI `10.7554/eLife.03674`) |
| `6KX8` | mCRY2 (`Q9R194`) | `A, B` (`2`) | `TH301` (`DYX`) | `CRY2-selective` | `2.25` / `0.2187` | `W417` `in` (`+91.67`°, `+92.01`°) | CRY2-selective phenylpyrazole; cyclopentyl stacks with intrinsic `W417` `in` (lid loop crystal-packed) (PMID `32231341`, DOI `10.1038/s41589-020-0505-1`) |
| `7D0N` | mCRY2 (`Q9R194`) | `A` (`1`) | `APO` (`APO`) | `none` | `2.80` / `0.2934` | `W417` `in` (`+85.60`°) | Intrinsic reference mCRY2 apo (N-terminal lid loop unrestrained); `W417` `in` + `F424` $\pi$-stack + `C420` S–$\pi$ (PMID `34172584`, DOI `10.1073/pnas.2026191118`) |
| `7EJ9` | mCRY2 (`Q9R194`) | `A, B` (`2`) | `TH301` (`DYX`) | `CRY2-selective` | `2.60` / `0.2338` | `W417` `in` (`+88.84`°, `+87.53`°) | Alternative space group mCRY2–`TH301` without lid-loop crystal packing; confirms `W417` `in` (PMID `34172584`, DOI `10.1073/pnas.2026191118`) |
| `7V8Y` | mCRY2 (`Q9R194`) | `A` (`1`) | `SHP1703` (`5YH`) | `CRY2-selective` | `1.90` / `0.2063` | `W417` `in` (`+76.53`°) | Enantiopure `(R)-SHP656` (`SHP1703`); 2-imidazolidinone interacts with intrinsic `W417` `in` and `W310` (PMID `36161947`, DOI `10.1073/pnas.2203936119`) |
| `7V8Z` | mCRY2 (`Q9R194`) | `A` (`1`) | `SHP656` (`5YH`) | `CRY2-selective` | `1.95` / `0.2020` | `W417` `in` (`+76.00`°) | Racemic `SHP656` crystallized selectively as `(R)`-eutomer (`5YH`) with intrinsic `W417` `in` (PMID `36161947`, DOI `10.1073/pnas.2203936119`) |

*Audit exclusions verified against RCSB PDB entities*: `6LUF` (*Vibrio cholerae* FlrC Y290A), `7WVB` (human fructose-1,6-bisphosphatase 1 R50A), `8H1L` (*Runella slithyformis* glucose-2-epimerase), `9DC0` (avian outgroup *Erithacus rubecula* CRY1), and `8DD7` (*Drosophila melanogaster* Type-I CRY + Timeless fusion carrying only a human MGMT tag) are non-mammalian or non-cryptochrome entries and are excluded from the mammalian census.

---

## 3. Reference Mammalian Cryptochrome Modulator Panel (`20` Profiled Scaffolds & Stereoisomers)

| # | Modulator | Scaffold & Stereochemistry | Isoform Selectivity & Functional Mode | CCT Exon 10 Required? | PDB IDs | Database Identifiers |
|---|---|---|---|---|---|---|
| 1 | `KL001` | Carbazole-hydroxypropyl-methanesulfonamide (racemate) | Pan-CRY stabilizer / activator (competes with `FBXL3` tail) | No | `4MLP`, `7DLI` | `CHEMBL1498001`, CID `2888648` |
| 2 | `(R)-KL001` | `(2R)`-Carbazole-hydroxypropyl-methanesulfonamide (`H8X`) | Pan-CRY active eutomer (fits CRY1 `W399` `out` & CRY2 `W417` `in`) | No | `7DLI`, `4MLP` | CID `1367680` |
| 3 | `(S)-KL001` | `(2S)`-Carbazole-hydroxypropyl-methanesulfonamide (`2CX`) | Less-active distomer (initially modeled in `4MLP`, re-refined to `(R)`) | No | `4MLP` | CID `1367681` |
| 4 | `KL002` | Carbazole-hydroxypropyl-(2-iodophenyl)methanesulfonamide | Pan-CRY stabilizer / activator (`Per2-dLuc` $\mathrm{EC}_{50} = 1.3$ µM in `AID 1411247`) | No | — | `CHEMBL4278357`, CID `2904281` |
| 5 | `KL003` | Carbazole-hydroxypropyl-methanesulfonamide derivative | Pan-CRY stabilizer / activator | No | — | Hirota et al. 2012 |
| 6 | `KL044` | Carbazole-acetamide-chlorobenzonitrile (`DYR`) | Pan-CRY stabilizer (~10-fold more potent than `KL001`) | No | `6KX5` | CID `91827381` |
| 7 | `SHP656` (`Compound 50`) | 3,6-Difluorocarbazole-hydroxypropyl-2-imidazolidinone (racemate) | CRY2-selective PHR-autonomous stabilizer with antiglioblastoma activity | No | `7V8Z` | `CHEMBL4206029`, CID `91938072` |
| 8 | `SHP1703` (`(R)-SHP656`) | 3,6-Difluorocarbazole-`(2R)`-hydroxypropyl-2-imidazolidinone (`5YH`) | CRY2-selective active `(R)`-eutomer (`>10`-fold over `SHP1704` in `Per2` repression) | No | `7V8Y`, `7V8Z` | `CHEMBL5865969`, CID `118415358` |
| 9 | `SHP1704` (`(S)-SHP656`) | 3,6-Difluorocarbazole-`(2S)`-hydroxypropyl-2-imidazolidinone | Less-active `(S)`-distomer | No | — | Miller et al. 2022 |
| 10 | `KL101` | Dihydrothienopyrazole dimethylbenzamide (`DYU`) | CRY1-selective stabilizer in cells (fits `W399` `out`, clashes with `W417` `in`) | **Yes** | `6KX6` | CID `4626654` |
| 11 | `TH301` | Dihydrothienopyrazole-dioxide cyclopentanecarboxamide (`DYX`) | CRY2-selective stabilizer in cells (stacks with `W417` `in`, flips `W399` `out` $\to$ `in`) | **Yes** | `6KX7`, `6KX8`, `7EJ9` | CID `4653191` |
| 12 | `KL201` | Tetrahydrobenzothienopyrimidine *o*-bromobenzamide (`EUL`) | CRY1-selective stabilizer (`upside-down` pose in `W399` `out` pocket) | **Yes** | `6LUE` | CID `1330855` |
| 13 | `TH303` | Dihydrothienopyrazole-dioxide benzophenone (`GOF`) | First-in-class PHR-autonomous CRY1-selective stabilizer (ejects `W399` into aux pocket) | No | `7D1C` | CID `4390346` |
| 14 | `TH129` | Dihydrothienopyrazole benzophenone hybrid (`GOC`) | PHR-autonomous CRY1-selective stabilizer (ejects `W399` into aux pocket; `F409` stack) | No | `7D19` | CID `3364232` |
| 15 | `GO1323` & `GO1423` | Azobenzene / tetra-*ortho*-fluoroazobenzene analogs of `TH129` | Light-activated `cis`-isomer PHR-autonomous CRY1-selective photoswitches | No | — | Kolarski et al. 2021 |
| 16 | `TH401` | 1-Methylbenzimidazole sulfanylacetohydrazide (`6I3`) | Functionally pan-CRY stabilizer (CRY2-leaning $\Delta T_m$; dual `H359` H-bonds, no `S396` H-bond) | No | `7WVA` | CID `9560102` |
| 17 | `GO044` & `GO200` | C–H activation-derived carbazole analogs of `KL001` | Circadian period-shortening CRY modulators | — | — | Oshima et al. 2015 |
| 18 | `KS15` | 2-Ethoxypropanoic acid *O*-(4-bromobenzyl)oxime | Pan-CRY inhibitor (blocks CRY:BMAL1, enhances E-box transcription) | No | — | CID `25114872` |
| 19 | `SJ019` (`2a`) & `2d`/`5d` | Phenoxyacetic acid *O*-benzyloxime bioisosteres of `KS15` | Pan-CRY inhibitors & circadian amplitude enhancers (`2d` SPR $K_D$ ~380–389 µM) | No | — | Jeong et al. 2021 |
| 20 | `M47` | Indoline-carbonyl chlorophenyl dioxatricyclotridecatetraenone | PHR-autonomous CRY1-selective destabilizer (clashes with CRY2 `W310` $-65^\circ$ $\chi_1$) | No | — | CID `23601714` |

---

## 4. Substring-Verified Verbatim Quotes Across the Four Selectivity Mechanisms (`34` Quotes)

### Mechanism 1 — Intrinsic Gatekeeper Tryptophan Conformational Isomerism (`W399` `"out"` vs `W417` `"in"`) Despite `16/17` Pocket Sequence Identity

1. **Q01 — Miller et al. (2021) *PNAS*, Results [P1]** (`PMC8255803`, PMID `34172584`, DOI `10.1073/pnas.2026191118`):
   > The FAD pocket, located in the C-terminal α-helical domain, is composed of 17 residues that interact with compounds. Nine residues (Q289, W292, R293, H355, H359, L385, I392, W399, and L400 in mouse CRY1) display conformational differences among previously reported CRY crystal structures (Table 1 and SI Appendix, Table S1), while the remaining residues are stable and show no or only small differences.

2. **Q02 — Miller et al. (2021) *PNAS*, Results [P1]** (`PMC8255803`, PMID `34172584`, DOI `10.1073/pnas.2026191118`):
   > CRY1 I392 (CRY2 V410) is the only variant residue in the FAD pocket between CRY1 and CRY2, but CRY1 I392V and CRY2 V410I mutations do not affect KL101 and TH301 selectivity (16).

3. **Q03 — Kolarski et al. (2021) *J. Am. Chem. Soc.*, Introduction [P1]** (`PMC7863067`, PMID `33464888`, DOI `10.1021/jacs.0c12280`):
   > However, high similarity of the FAD-binding pocket (16 out of 17 residues are identical in CRY1 and CRY2) in the PHR9,10 has rendered the design of isoform-selective compounds challenging, ever since the discovery of a compound targeting both CRY1 and CRY2.11

4. **Q04 — Miller & Hirota (2022) *Front. Physiol.*, Molecular Interactions of CRYs With Compounds [P1]** (`PMC8831909`, PMID `35153842`, DOI `10.3389/fphys.2022.837280`):
   > The FAD pocket is composed of three subregions: (1) Hydrophobic region 1 consisting of mouse CRY1 residues W292, F296, W399, and L400 (W310, F314, W417, and L418 in CRY2); (2) Affinity region: CRY1 residues Q289, H355, H359, and S396 (Q307, H373, H377, and S414 in CRY2); and (3) Hydrophobic region 2: CRY1 residues R358, A362, F381, L385, A388, I392, and W397 (R376, A380, F399, L403, A406, V410, and W415 in CRY2; Figures 3, 4). These 15 residues represent residues that most often interact with compounds, and CRY1 S396/CRY2 S414 in the affinity region form a canonical hydrogen bond in all compound structures.

5. **Q05 — Miller et al. (2021) *PNAS*, Results [P12]** (`PMC8255803`, PMID `34172584`, DOI `10.1073/pnas.2026191118`):
   > Of particular interest was the differential orientation of CRY1 W399/CRY2 W417 (designated the gatekeeper tryptophan due to rotamer interactions with the lid loop): “out” orientation in CRY1 and “in” orientation in CRY2. This conformational isomerism correlated to distinct lid loop structures and interactions, where F424 and Q425 in CRY2 were rotated ∼180° around the main chain, relative to F406 and Q407 in CRY1, and structural differences pervaded until the C-terminal ends of the lid loops (Fig. 3A and SI Appendix, Fig. S4A).

6. **Q06 — Miller et al. (2021) *PNAS*, Results [P17]** (`PMC8255803`, PMID `34172584`, DOI `10.1073/pnas.2026191118`):
   > In contrast, artificially modeled CRY2-apo W417 “out” induced steric clashes with W310 and F423 (SI Appendix, Fig. S5F) that resulted in W417 rotating to an “in” conformation after ∼50 ns of MD simulation, and it remained in that conformation for the rest of the trajectory (SI Appendix, Fig. S5 D, Middle and Bottom).

7. **Q07 — Miller et al. (2021) *PNAS*, Materials and Methods [P3]** (`PMC8255803`, PMID `34172584`, DOI `10.1073/pnas.2026191118`):
   > For CRY1-PG4(removed) W399 “in” and CRY2-apo W417 “out” model simulations, the χ2 torsion angles for CRY1 W399 and CRY2 W417 were changed from −78.8 and 85.6 to 85.7 and −78.9, respectively.

---

### Mechanism 2 — Lid-Loop Stabilization (`W399`–`Q407` vs `W417`–`F424`–`C420`) & Mutagenesis Selectivity Inversion (`Q407A`, `F406A`, `F423A/F424A`)

8. **Q08 — Miller et al. (2021) *PNAS*, Results [P5]** (`PMC8255803`, PMID `34172584`, DOI `10.1073/pnas.2026191118`):
   > W417 adopted an “in” conformation (ξ3-carbon orientated down) and formed a stacking interaction with F424 in the lid loop, which in turn formed a sulfur–π interaction with C420. This W417–F424–C420 (π–π–sulfur–π) interaction is unique among CRY crystal structures and appears to stabilize both the N-terminal portion of the lid loop and the “in” conformation of W417.

9. **Q09 — Miller et al. (2021) *PNAS*, Results [P6]** (`PMC8255803`, PMID `34172584`, DOI `10.1073/pnas.2026191118`):
   > The interaction energies calculated for W417–F424 and F424–C420 from MD simulation trajectories were −4.02 and −2.87 kcal/mol, respectively, showing energetically favorable interactions.

10. **Q10 — Miller et al. (2021) *PNAS*, Results [P7]** (`PMC8255803`, PMID `34172584`, DOI `10.1073/pnas.2026191118`):
    > In the CRY1-PG4 (7D0M) crystal structure (Fig. 2A), the FAD pocket residue W399 adopted an “out” conformation (Fig. 2B). In this configuration, W399 formed N–H aryl and H-bond interactions with Q407 in the lid loop, which are supported by clearly defined electron density for both W399 and the N-terminal portion of the lid loop (Fig. 2B).

11. **Q11 — Miller et al. (2021) *PNAS*, Results [P8]** (`PMC8255803`, PMID `34172584`, DOI `10.1073/pnas.2026191118`):
    > The calculated interaction energy between W399 and Q407 was −6.76 kcal/mol, showing an energetically favorable interaction that correlated to the stable conformation of the lid loop N-terminal region in the simulation with relatively low RMSF values (Fig. 2D).

12. **Q12 — Miller et al. (2021) *PNAS*, Results [P20]** (`PMC8255803`, PMID `34172584`, DOI `10.1073/pnas.2026191118`):
    > The F423A mutant showed a reduced response to TH301, without affecting response to KL101. Interestingly, the F423A/F424A double mutant showed the lowest response to TH301 and a significantly increased response to KL101 (Fig. 4A and SI Appendix, Fig. S6A), resulting in reversed preference of TH301 and KL101.

13. **Q13 — Miller et al. (2021) *PNAS*, Results [P20]** (`PMC8255803`, PMID `34172584`, DOI `10.1073/pnas.2026191118`):
    > A double-mutant F405A/F406A (equivalent to CRY2 F423A/F424A) showed the same response to KL101 and TH301 as wild-type CRY1, while F406A mutant resulted in a blunted response to KL101 (Fig. 4A and SI Appendix, Fig. S6A).

14. **Q14 — Miller et al. (2021) *PNAS*, Results [P22]** (`PMC8255803`, PMID `34172584`, DOI `10.1073/pnas.2026191118`):
    > Next, we designed a CRY1 Q407A mutant to perturb a CRY1-specific interaction with the gatekeeper. Compared with the wild type, this mutant showed a dramatically reduced response to KL101 and an increased response to TH301 (Fig. 4A and SI Appendix, Fig. S6A), therefore reversed preference of KL101 and TH301, supporting the role of a W399–Q407 interaction in compound selectivity.

15. **Q15 — Miller et al. (2022) *PNAS*, Results [P14]** (`PMC9546630`, PMID `36161947`, DOI `10.1073/pnas.2203936119`):
    > SHP656 elicited a more potent period-lengthening effect in CRY2-rescued cells than CRY1-rescued cells. In contrast, CRY2(F423A/F424A) dramatically reduced SHP656 response to a level comparable to CRY1 wild type (Fig. 3D). These results indicate that CRY2 lid loop mutation interferes with SHP656 selectivity mechanisms.

---

### Mechanism 3 — Disordered C-Terminal Tail (`CCT` / Exon 10 `FMGY`) Requirement vs PHR-Autonomous Selectivity (`TH303`, `TH129`, `SHP656`/`SHP1703`, `M47`)

16. **Q16 — Miller & Hirota (2022) *Front. Physiol.*, Role of CCTs in Isoform Selectivity [P1]** (`PMC8831909`, PMID `35153842`, DOI `10.3389/fphys.2022.837280`):
    > Chimeric CRY1 and CRY2 proteins containing their respective PHRs but with segment-swapped CCTs from their opposite isoforms are non-responsive to KL101 and TH301 (Miller et al., 2020b), demonstrating that CCT interactions with their respective PHRs differ between CRY isoforms. In contrast, CCT-swapping in combination with lid loop mutations (CRY1 Q407A and CRY2 F424A) can influence compound selectivity (Miller et al., 2021), suggesting their interplay. Segment swapping and truncations of CRY CCTs have determined that the region encoded by exon 10 is required for the effects of KL101 and TH301 (Miller et al., 2020b).

17. **Q17 — Miller & Hirota (2022) *Front. Physiol.*, Role of CCTs in Isoform Selectivity [P1]** (`PMC8831909`, PMID `35153842`, DOI `10.3389/fphys.2022.837280`):
    > Furthermore, a hydrophobic patch (Phe-Met-Gly-Tyr) in human CRY1 exon 10 is reported to interact with the PHR by nuclear magnetic resonance spectroscopy (Parico et al., 2020).

18. **Q18 — Parico & Partch (2020) *Cell Commun. Signal.*, Main text [P3]** (`PMC7667820`, PMID `33198762`, DOI `10.1186/s12964-020-00665-z`):
    > Exon 10 has been implicated at binding near the FAD-binding pocket [37], while exon 11 inhibits CLOCK PAS-B binding at the secondary pocket and deletion of exon 12 has no effect on affinity of the tail for the PHR domain [35]

19. **Q19 — Parico & Partch (2020) *Cell Commun. Signal.*, Main text [P13]** (`PMC7667820`, PMID `33198762`, DOI `10.1186/s12964-020-00665-z`):
    > Although they similarly bind to the highly conserved FAD-binding pocket of their respective CRY targets, both small molecules require the intrinsically disordered tails for selectivity and the stabilization of cryptochromes in cells [37]. To identify how the tails contribute to selectivity, chimeras swapping regions of the tail between CRY1 and CRY2 revealed that the PHR domain-proximal exon 10 is required for selectivity in cells [37].

20. **Q20 — Kolarski et al. (2021) *J. Am. Chem. Soc.*, Results [P5]** (`PMC7863067`, PMID `33464888`, DOI `10.1021/jacs.0c12280`):
    > CRY1 and CRY2 proteins consist of a highly conserved PHR and a diversified CCT. KL101 requires the CCT for its CRY1-selective effect and, therefore, interacts with CRY1(PHR) and CRY2(PHR) similarly in in vitro thermal shift assays12 (Figure 2D). To our surprise, TH303 and TH129 showed strongly reduced interaction with CRY2(PHR) compared with CRY1(PHR) (Figure 2D). Therefore, TH303 and TH129 are the first-in-class compounds selectively targeting CRY1(PHR).

21. **Q21 — Kolarski et al. (2021) *J. Am. Chem. Soc.*, Results [P8]** (`PMC7863067`, PMID `33464888`, DOI `10.1021/jacs.0c12280`):
    > Compared to CRY1-KL101,12 the significantly increased steric bulk of the benzophenone caused a large conformational change in the side chain of W399, which was ejected from the FAD-binding pocket and inserted into an “auxiliary pocket” composed of F295, F296, A299, F306, I314, M398, and S404, leading to a positional shift of ∼6 Å at the ζ3-carbon (Figures 3C and S2). The auxiliary pocket is typically occupied by F405 in the lid loop (in CRY1-apo and CRY1-KL101). Insertion of W399 into this pocket in CRY1-TH303 and CRY1-TH129 resulted in the ejection of F405 and conformational rearrangement of the lid loop inducing an interaction of F409 with the benzoyl group (Figure 3C).

22. **Q22 — Miller et al. (2022) *PNAS*, Results [P4]** (`PMC9546630`, PMID `36161947`, DOI `10.1073/pnas.2203936119`):
    > Compared to KL001, SHP656 showed a preference for CRY2 over CRY1. Furthermore, SHP656 showed a preference for recombinant CRY2(PHR) over CRY1(PHR) compared to KL001 in an in vitro thermal shift assay (Fig. 2H). Together, these data indicate that SHP656 exerts its effects by directly and preferentially interacting with CRY2.

---

### Mechanism 4 — Stereoselective & Scaffold-Specific Induced Fit (`SHP1703` `(R)`-Eutomer, `KL201` Upside-Down Pose, `KL001` Pan-Isoform Flexibility, `TH401`, Destabilizer `M47`, and `FBXL3` E3 Ligase Competition)

23. **Q23 — Hirota et al. (2012) *Science*, Body [P4]** (`PMC3589997`, PMID `22798407`, DOI `10.1126/science.1223710`):
    > Flavin adenine dinucleotide (FAD), a cofactor of CRY, inhibited CRY1 interaction with the affinity resin when added in excess (500–5000 µM, Figs. 2C and S9). Moreover, CRY1 proteins with mutations in the FAD binding sites (CRY1D387N and CRY1N393D) (17) interacted very weakly with the affinity resin (Fig. 2D). Thus, KL001 selectively interacts with CRY.

24. **Q24 — Xing et al. (2013) *Nature*, Introduction [P13]** (`PMC3618506`, PMID `23535598`, DOI `10.1038/nature11964`):
    > Strikingly, the last residue of the tail, Trp428, reaches the core of the FAD-binding pocket and physically occupies the cofactor site.

25. **Q25 — Xing et al. (2013) *Nature*, Introduction [P14]** (`PMC3618506`, PMID `23535598`, DOI `10.1038/nature11964`):
    > While donating a hydrogen bond to the backbone carbonyl group of Gln307 in mCRY2, the indole ring of Trp428 makes multiple hydrophobic contacts with mCRY2. The carboxyl group of Trp428 forms additional hydrogen bonds with mCRY2 Ser414 and a signature arginine residue, Arg376 (Fig. 5c, d).

26. **Q26 — Nangle et al. (2013) *Cell Res.*, Body [P5]** (`PMC3847572`, PMID `24080726`, DOI `10.1038/cr.2013.136`):
    > Instead of interacting with the outer crater, the methanesulfonamide group of KL001 is anchored at an outer vestibule of the FAD-binding pocket, where the FBXL3 C-terminal tail enters in the Skp1-FBXL3-CRY2 structure (Figure 1F and Supplementary information, Figure S2). Overall, the clock-modulating small molecule represents a molecular chimera — one half of it resembles part of the FAD cofactor and the other half sterically imitates the tail of the ubiquitin ligase.

27. **Q27 — Miller et al. (2021) *PNAS*, Results [P18]** (`PMC8255803`, PMID `34172584`, DOI `10.1073/pnas.2026191118`):
    > Modeling the R form of KL001 into the CRY2-KL001 (4MLP) structure and its refinement revealed that the structure has bound R form and not S form. Because the compound used for crystallization was from a racemic mixture, the result suggested that (R)-KL001 was the active form. (R)-KL001 bound to both CRY1 and CRY2 pockets with a slight shift of the methansulfonamide to avoid a steric clash with CRY2 W417 “in”, without affecting the original gatekeeper conformation (Fig. 3E). These data show that KL001 can bind to the FAD pockets of CRY1 and CRY2 with distinct gatekeeper “out” or “in” conformations, likely due to the small and flexible functional groups.

28. **Q28 — Miller et al. (2022) *PNAS*, Results [P9]** (`PMC9546630`, PMID `36161947`, DOI `10.1073/pnas.2203936119`):
    > The 2-imidazolidinone group in SHP656 has considerably less steric bulk and less potential flexibility compared to the methanesulfonamide in KL001 and formed a hydrophobic interaction with W417 as well as an edge-to-face interaction with W310 (Fig. 3A).

29. **Q29 — Miller et al. (2022) *PNAS*, Results [P15]** (`PMC9546630`, PMID `36161947`, DOI `10.1073/pnas.2203936119`):
    > Although SHP656 was a racemic mixture, only the R form of SHP656 bound to CRY2 in the CRY2-SHP656 crystal structure (Fig. 3A), suggesting that this is the active form. We therefore synthesized SHP1703, which contained pure R form (Fig. 4A and SI Appendix, Fig. S4A), and analyzed its effect on circadian rhythms of Bmal1-dLuc and Per2-dLuc reporters in U2OS cells (Fig. 4 B and C). As expected, SHP1703 showed higher potency than SHP656 in period lengthening and Per2 repression. In contrast, the S form of SHP656 (SHP1704) exhibited >10-fold lower potency than SHP1703 in Per2 repression (SI Appendix, Fig. S4B).

30. **Q30 — Miller & Hirota (2022) *Front. Physiol.*, Molecular Interactions of CRYs With Compounds [P8]** (`PMC8831909`, PMID `35153842`, DOI `10.3389/fphys.2022.837280`):
    > The structure of CRY1 in complex with KL201 (PDB: 6LUE) revealed a unique interaction with a thienopyrimidine scaffold (Miller et al., 2020a). Compared to KL001 and KL044 (see below), KL201 appears to bind upside down in the FAD pocket with the fused tricyclic thienopyrimidine and cyclohexyl moiety occupying hydrophobic region 1, instead of hydrophobic region 2 (Figure 5D). In this orientation, KL201 fits to a gatekeeper “out” conformation.

31. **Q31 — Miller & Hirota (2022) *Front. Physiol.*, Molecular Interactions of CRYs With Compounds [P8]** (`PMC8831909`, PMID `35153842`, DOI `10.3389/fphys.2022.837280`):
    > SAR analyses of KL201 derivatives identified an essential role of the bromophenyl group (interacted with residues in hydrophobic region 2) in compound activity and a size-dependent effect of the cyclohexyl (interacted with W292 and W399; Miller et al., 2020a).

32. **Q32 — Yagi et al. (2022) *F1000Research*, Results and discussion [P7]** (`PMC9523283`, PMID `36226040`, DOI `10.12688/f1000research.124658.2`):
    > One notable difference in the binding mode of TH401, compared to almost all other CRY-interacting compounds, was the absence of a canonical H-bond between the linker (connecting the methylbenzimidazole and trimethoxyphenyl moieties) and S396. Instead, H359 interacted with the sulfanylacetohydrazide linker by forming two hydrogen bonds, one with the hydrazide carbonyl and the other with a hydrazide nitrogen ( Figure 3A).

33. **Q33 — Gul et al. (2022) *Nat. Commun.*, Results [P7 & P8]** (`PMC9643396`, PMID `36347873`, DOI `10.1038/s41467-022-34582-1`):
    > The molecule did not affect the half-life of CRY1- R293A-W399L compared to DMSO control (Fig. 2F). This suggested that M47 binds the computationally predicted amino acids in the “FAD-binding” region of CRY1.

34. **Q34 — Gul et al. (2022) *Nat. Commun.*, Results [P15]** (`PMC9643396`, PMID `36347873`, DOI `10.1038/s41467-022-34582-1`):
    > To probe the orientation of these amino acids in entire simulations of CRY1 and CRY2, χ1 dihedral angle of Trp292 (Trp310 in CRY2) and Ser396 (Ser414 in CRY2) were calculated. The distribution of these dihedral angles was about −65° conformation for Trp310 in CRY2 while Trp292 in CRY1was at trans conformation (Fig. 3D).

---

## 5. Full Bibliography (`20` Primary & Review Sources + Structural Depositions)

1. **Hirota T, Lee JW, St John PC, Sawa M, Iwaisako K, Noguchi T, Pongsawakul PY, Sonntag T, Welsh DK, Brenner DA, Doyle FJ 3rd, Schultz PG, Kay SA** (2012). Identification of small molecule activators of cryptochrome. *Science* (PMID `22798407`, PMCID `PMC3589997`, DOI `10.1126/science.1223710`).
2. **Xing W, Busino L, Hinds TR, Marionni ST, Saifee NH, Bush MF, Pagano M, Zheng N** (2013). $\mathrm{SCF}^{\text{Fbxl3}}$ ubiquitin ligase targets cryptochromes at their cofactor pocket. *Nature* (PMID `23535598` / PDB primary citation PMID `23503662`, PMCID `PMC3618506`, DOI `10.1038/nature11964`).
3. **Nangle S, Xing W, Zheng N** (2013). Crystal structure of mammalian cryptochrome in complex with a small molecule competitor of its ubiquitin ligase. *Cell Research* (PMID `24080726`, PMCID `PMC3847572`, DOI `10.1038/cr.2013.136`).
4. **Lee JW, Hirota T, Kumar A, Kim NJ, Irle S, Kay SA** (2015). Development of Small-Molecule Cryptochrome Stabilizer Derivatives as Modulators of the Circadian Clock. *ChemMedChem* (PMID `26174033`, PMCID `PMC4576822`, DOI `10.1002/cmdc.201500260`).
5. **Oshima T, Yamanaka I, Kumar A, Yamaguchi J, Nishiwaki-Ohkawa T, Muto K, Kawamura R, Hirota T, Yagita K, Irle S, Kay SA, Yoshimura T, Itami K** (2015). C–H activation generates period-shortening molecules that target cryptochrome in the mammalian circadian clock. *Angewandte Chemie International Edition* (PMID `25924789`, DOI `10.1002/anie.201502942`).
6. **Humphries PS, Bersot R, Kincaid J, Mabery E, McCluskie K, Park T, Renner T, Riegler E, Steinfeld T, Turtle ED, Wei ZL, Willis E** (2016). Carbazole-containing sulfonamides and sulfamides: Discovery of cryptochrome modulators as antidiabetic agents. *Bioorganic & Medicinal Chemistry Letters* (PMID `26778255`, DOI `10.1016/j.bmcl.2015.12.102`, ChEMBL `CHEMBL3751804`, PubChem `AID 1272827`).
7. **Humphries PS, Bersot R, Kincaid J, Mabery E, McCluskie K, Park T, Renner T, Riegler E, Steinfeld T, Turtle ED, Wei ZL, Willis E** (2018). Carbazole-containing amides and ureas: Discovery of cryptochrome modulators as antihyperglycemic agents. *Bioorganic & Medicinal Chemistry Letters* (PMID `29292223`, DOI `10.1016/j.bmcl.2017.12.051`, ChEMBL `CHEMBL4184118`, PubChem `AID 1370816`).
8. **Miller S, Son YL, Aikawa Y, Makino E, Nagai Y, Srivastava A, Oshima T, Sugiyama A, Hara A, Abe K, Hirata K, Oishi S, Hagihara S, Sato A, Tama F, Itami K, Kay SA, Hatori M, Hirota T** (2020). Isoform-selective regulation of mammalian cryptochromes. *Nature Chemical Biology* (PMID `32231341`, DOI `10.1038/s41589-020-0505-1`).
9. **Miller S, Aikawa Y, Sugiyama A, Nagai Y, Hara A, Oshima T, Amaike K, Kay SA, Itami K, Hirota T** (2020). An Isoform-Selective Modulator of Cryptochrome 1 Regulates Circadian Rhythms in Mammals. *Cell Chemical Biology* (PMID `32502390`, DOI `10.1016/j.chembiol.2020.05.008`).
10. **Crane BR** (2020). Winding down: Selectively drugging a promiscuous pocket in cryptochrome lengthens circadian rhythms. *Cell Chemical Biology* (PMID `32946806`, PMCID `PMC8042606`, DOI `10.1016/j.chembiol.2020.08.015`).
11. **Parico GCG, Partch CL** (2020). The tail of cryptochromes: an intrinsically disordered cog within the mammalian circadian clock. *Cell Communication and Signaling* (PMID `33198762`, PMCID `PMC7667820`, DOI `10.1186/s12964-020-00665-z`).
12. **He B, Chen Z** (2020). Recent advances in modulators of circadian rhythms: an update and perspective. *Journal of Enzyme Inhibition and Medicinal Chemistry* (PMID `32588672`, PMCID `PMC7717701`, DOI `10.1080/14756366.2020.1772249`).
13. **Kolarski D, Miller S, Oshima T, Nagai Y, Aoki Y, Kobauri P, Srivastava A, Sugiyama A, Amaike K, Sato A, Tama F, Szymanski W, Feringa BL, Itami K, Hirota T** (2021). Photopharmacological Manipulation of Mammalian CRY1 for Regulation of the Circadian Clock. *Journal of the American Chemical Society* (PMID `33464888`, PMCID `PMC7863067`, DOI `10.1021/jacs.0c12280`).
14. **Jeong YU, Jin HE, Lim T, Choi Y, Jung H, Kang DM, Jang H, Son GH, Yoo SH, Chen Z, Kim K, Park HG, Suh YG** (2021). Development of Non-Ethoxypropanoic Acid Type Cryptochrome Inhibitors with Circadian Molecular Clock-Enhancing Activity by Bioisosteric Replacement. *Pharmaceuticals* (PMID `34073760`, PMCID `PMC8225008`, DOI `10.3390/ph14060496`).
15. **Miller S, Srivastava A, Nagai Y, Aikawa Y, Tama F, Hirota T** (2021). Structural differences in the FAD-binding pockets and lid loops of mammalian CRY1 and CRY2 for isoform-selective regulation. *Proceedings of the National Academy of Sciences of the United States of America* (PMID `34172584`, PMCID `PMC8255803`, DOI `10.1073/pnas.2026191118`).
16. **Miller S, Hirota T** (2022). Structural and Chemical Biology Approaches Reveal Isoform-Selective Mechanisms of Ligand Interactions in Mammalian Cryptochromes. *Frontiers in Physiology* (PMID `35153842`, PMCID `PMC8831909`, DOI `10.3389/fphys.2022.837280`).
17. **Yagi M, Miller S, Nagai Y, Inuki S, Ohno H, Hirota T** (2022). A methylbenzimidazole derivative regulates mammalian circadian rhythms by targeting Cryptochrome proteins. *F1000Research* (PMID `36226040`, PMCID `PMC9523283`, DOI `10.12688/f1000research.124658.2`; v1 PDB citation DOI `10.12688/f1000research.124658.1`).
18. **Miller S, Kesherwani M, Chan P, Nagai Y, Yagi M, Cope J, Tama F, Kay SA, Hirota T** (2022). CRY2 isoform selectivity of a circadian clock modulator with antiglioblastoma efficacy. *Proceedings of the National Academy of Sciences of the United States of America* (PMID `36161947`, PMCID `PMC9546630`, DOI `10.1073/pnas.2203936119`).
19. **Gul S, Akyel YK, Gul ZM, Isin S, Ozcan O, Spasic T, Adebali O, Ozturk N, Turkay M, Kavakli IH** (2022). Discovery of a small molecule that selectively destabilizes Cryptochrome 1 and enhances life span in *p53* knockout mice. *Nature Communications* (PMID `36347873`, PMCID `PMC9643396`, DOI `10.1038/s41467-022-34582-1`).
20. **Cell Biology International Review** (2025). Targeting Cryptochromes in Chronic Diseases. *Cell Biology International* (PMCID `PMC12605711`, DOI `10.1002/cbin.70087`).

*Additional crystallographic primary citations in the 24-entry RCSB PDB census*: Czarna et al. (2013) *Cell* (PMID `23746849`, DOI `10.1016/j.cell.2013.05.011`, `4K0R`); Schmalen et al. (2014) *Cell* (PMID `24855952`, DOI `10.1016/J.CELL.2014.03.057`, `4CT0`); Nangle et al. (2014) *eLife* (PMID `25127877`, DOI `10.7554/eLife.03674`, `4U8H`); Michael et al. (2017) *PNAS* (PMID `28143926`, DOI `10.1073/pnas.1615310114`, `5T5X`); Fribourgh et al. (2020) *eLife* (PMID `32101164`, DOI `10.7554/eLife.55275`, `6OF7`).
