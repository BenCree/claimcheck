# T005: Mammalian Cryptochrome Isoform Selectivity (`CRY1` vs `CRY2`)

## Why Mammalian Cryptochromes Are a Textbook Testbed for `claimcheck`

Mammalian circadian cryptochromes (`CRY1` and `CRY2`) pose one of structural chemical biology's sharpest traps for naive AI-assisted drug discovery:

1. **Sequence conservation vs dynamic 3D selectivity**: Across the `17` FAD-pocket contact residues in the photolyase homology region (PHR), **`16` of `17` (`94.12%`) are identical** between `CRY1` and `CRY2` (sole conservative variant: `I392` vs `V410` in mouse / `V411` in human, whose point swap does not alter `KL101` or `TH301` selectivity), and the `8`-residue lid loop (`FFQQFFHC`) is **`8/8` (`100%`) sequence-identical**. Yet unrestrained crystal structures (`7D0M` vs `7D0N`) reveal intrinsic conformational isomerism of the gatekeeper tryptophan (`W399` `"out"` in `CRY1` vs `W417` `"in"` in mouse `CRY2` / `W418` `"in"` in human `CRY2`) coupled to an ~180° main-chain flip of the lid loop (`Q407` N–H aryl contact in `CRY1` vs `W417`–`F424`–`C420` $\pi$–$\pi$–sulfur–$\pi$ triad in `CRY2`).
2. **Belief-graph caveat propagation when rigid homology assumptions fail**: Because human `CRY1` (`Q16526`) and human `CRY2` (`Q49AN0`) currently have `0` experimental structures in the RCSB PDB (`24` mouse entries, `36` chains), rigid-receptor homology docking assumes that sequence-identical pocket and lid residues stay structurally invariant across isoforms. When `claimcheck.relate` refutes that structural-invariance assumption (`S1`), `claimcheck.belief` automatically propagates an explicit caveat onto `rigid_homology_docking_shortlist` while leaving `isoform_selective_lead_triage` clean.
3. **Stereoselective SAR, orthogonal assays, and heavy-atom baselines**: Across `247` human `Per2-dLuc` modulators (`CHEMBL4257306` / `AID 1411247`), `15` matched cyclic-headgroup epimer pairs (`CHEMBL5732988` / `AID 1797653`), and `9` dual-assay compounds (`CRY1-FLAG3` stabilization `AID 1411248` vs `Per2-dLuc` period `AID 1411247`), `claimcheck` tests 3,6-difluorocarbazole enrichment, matched stereoisomer potency shifts, heavy-atom size baselines, known-answer displacement rulers (satisfying `claimcheck.scrutiny`'s `unvalidated_distance` guard), and random controls — with zero custom verdict math.

See [`LITERATURE_QUOTES.md`](LITERATURE_QUOTES.md) for the complete residue-numbering concordance (`P97784` / `Q16526` / `Q9R194` / `Q49AN0`, including the `+19` human `CRY2` `W418` offset), the `24`-structure / `36`-chain RCSB PDB census, `34` substring-verified verbatim quotes across all four selectivity mechanisms, and the `20`-paper bibliography. Recomputed point estimates and 95% confidence intervals are emitted to `results/claims.json` and rendered side-by-side with Nature-spec figures in `results/dashboard.html`.

---

## Quick Start (Standalone Python, No Jupyter or Mamba Required)

### 1. Set up Python >= 3.11 (pick Path A or Path B)

Every command block is chained with `&&` and ends with `python --version` so any missing tool stops immediately with a clear error message.

#### Path A — Recommended: Fast `venv` + `pip` / `uv` (no Mamba required, ~15 seconds)

```bash
git clone https://github.com/BenCree/claimcheck.git && \
  cd claimcheck && \
  python3 -m venv .venv && \
  source .venv/bin/activate && \
  python --version && \
  pip install -e ".[figures,graph]" snakemake && \
  cd tutorials/T005_cryptochrome_isoform_selectivity && \
  python --version
```

*(With [`uv`](https://docs.astral.sh/uv/): replace the `venv` + `pip` lines with `uv venv && source .venv/bin/activate && python --version && uv pip install -e ".[figures,graph]" snakemake`.)*

#### Path B — Conda / Miniforge (`mamba`)

> No `mamba`? Install [Miniforge](https://github.com/conda-forge/miniforge) (note: Ubuntu's apt hint `samba` and GitHub's `state-spaces/mamba` LLM are unrelated!). After installing Miniforge, initialize your shell once with `mamba shell init -s bash && source ~/.bashrc` (or `-s zsh && source ~/.zshrc`) before running `mamba activate`.

```bash
git clone https://github.com/BenCree/claimcheck.git && \
  cd claimcheck && \
  mamba env create -f tutorials/environment.yml && \
  mamba activate claimcheck-tutorials && \
  cd tutorials/T005_cryptochrome_isoform_selectivity && \
  python --version
```

---

### 2. Launch the Tutorial & Live Dashboard

```bash
python start_tutorial.py
```

- Runs `scripts/prepare_cryptochrome_data.py` and the full `claimcheck` adjudication pipeline (using `snakemake` when installed, or `claimcheck`'s pure-Python pipeline fallback automatically).
- Builds `results/claims.json`, `results/belief.json`, `results/croissant.json`, `results/dcat.ttl`, `results/graph.ttl`, `figures/claims/*.png`, and `results/dashboard.html`, then serves the live dashboard at `http://127.0.0.1:8765/`.
- Pass `--connect-mcp` (`python start_tutorial.py --connect-mcp`) to register the `claimcheck` MCP server in Claude Code at **`-s local`**, `--no-serve` to build static artifacts and exit, or `--reset` to rebuild cleanly from upstream CSVs.

---

### 3. Snakemake Workflow & Mechanical Verification Gates

From inside `tutorials/T005_cryptochrome_isoform_selectivity`:

```bash
snakemake -n all && \
  snakemake -c1 all && \
  python -m claimcheck.validate . --check && \
  python -m claimcheck.scrutiny . --check && \
  python -m claimcheck.grading . --origins
```

---

### 4. Local-Scoped Claude Code MCP Setup (`-s local`)

To register the `claimcheck` MCP server manually for this directory without creating untrusted `.mcp.json` files or polluting user-global config:

```bash
claude mcp add -s local claimcheck \
  --env PYTHONPATH="$PWD/../.." \
  -- "$(which python)" -m claimcheck.mcp_server "$PWD"
```

Once inside `claude`, follow the standard `claimcheck` operator loop:
1. `claimcheck_get_schema` and `claimcheck_get_context`
2. `claimcheck_validate` -> `claimcheck_run_snakemake` -> `claimcheck_get_verdicts`
3. `claimcheck_list_questions` -> `claimcheck_propose_experiment` -> `claimcheck_grade`

---

### 5. Interactive Jupyter Walkthrough & Literature Compendium

- **Interactive notebook**: [`tutorial.ipynb`](tutorial.ipynb) (`jupyter lab tutorial.ipynb`)
- **Literature quotes & PDB census**: [`LITERATURE_QUOTES.md`](LITERATURE_QUOTES.md)
