# Master Agent & Subagent Instructions (`claimcheck`)

Read [`docs/RULES.md`](docs/RULES.md) alongside this file before running experiments or editing code.

## 1. Core Premise ("The Referee Rule")

- **Nothing read from memory or guessed. No ad-hoc Python verdict math. Use `claimcheck`.**
- An AI agent or researcher generates data and pre-registers quantitative claims in `context.toml` **before** judging results.
- `claimcheck` is the impartial referee: it recomputes every statistic and 95% confidence interval over the declared `resampling_unit` and returns one of three verdicts:
  - `agrees` (`HOLDS`): prediction lies inside a sufficiently narrow 95% CI (or entire CI lies inside `claimed_range`).
  - `refuted` (`REFUTED`): 95% CI excludes the prediction.
  - `unverifiable` (`?`): CI is too wide, straddles a range boundary, has `< 3` independent units, or lacks required specification. **`unverifiable` is never a pass.**

## 2. Orchestration & Subagent Transparency Protocol

When acting as a master orchestrator across multi-part tasks:

1. **Three-Stage Fan-Out**:
   - **Stage 1 — Parallel Read-Only Audit (`research` / `worker`)**: Audit core invariants, MCP/workflow behavior, and UI/pedagogy concurrently before editing files.
   - **Stage 2 — Disjoint Parallel Implementation (`scientist` / `self`)**: Partition file ownership strictly so no two concurrent writers touch the same file or run conflicting `git` writes.
   - **Stage 3 — End-to-End & Visual Verification (`browser` + test gate)**: Run full `pytest` (which enforces `ruff` and `mypy` via `tests/test_style.py`), `claimcheck.validate --check`, `claimcheck.scrutiny`, and live browser inspection for UI changes.
2. **Detailed Live Progress Reporting**:
   - Never give opaque one-liners when orchestrating subagents. At each milestone, state:
     - Every active/completed subagent, its role, and its exact owned files.
     - Specific root causes found and concrete code changes made (`file:line`).
     - Exact verification metrics (`pytest` pass count, `ruff`/`mypy` error count, `validate` & `scrutiny` counts).
   - Address user feedback **point by point**, mapping every reported issue to the exact file, function, and test that resolves it.

## 3. Hard Repository & Mechanical Gates

Enforced automatically by `pytest`:

1. **Zero third-party imports in the core (`tests/test_dependencies.py`)**:
   - `relate.py`, `validate.py`, `dashboard.py`, `propose.py`, `mcp_server.py`, `belief.py`, `croissant.py`, `scrutiny.py`, `grading.py`, `conform.py`, `rulings.py`, `units.py`, `labels.py`, `scaffold.py`, `launchcheck.py`, `_io.py`, and `workflow/__init__.py` must import **only** the Python standard library.
   - Only modules registered in `emit._BUILTIN` / `emit._EXTRA_CONSUMERS` may import optional extras (`matplotlib` in `figures.py`; `rdflib` in `graph.py`, `dcat.py`, `psdi.py`, `corpus.py`, `evi.py`).
2. **No sidecar run receipts (`tests/test_dependencies.py`)**:
   - Snakemake's `.snakemake/metadata` already records input digests, code, command, and timings. Never write a function that hashes inputs into a custom receipt file.
3. **Pure-data `jobs.py` (`tests/test_jobs.py`)**:
   - Do not add file-writing, hashing, or subprocess calls (`write_text`, `mkdir`, `subprocess`, `hashlib`, `sha256`, `urlopen`) to `claimcheck/jobs.py`.
4. **Atomic file writes (`claimcheck/_io.py`)**:
   - Use `atomic_write_text` / `atomic_write_bytes` when writing JSON, TOML, HTML, Turtle, CSV, or PNG outputs so live HTTP dashboard refreshes and concurrent MCP readers never see truncated files.
5. **Single-command style & type gate (`tests/test_style.py`)**:
   - `ruff check .` (`py311`, `line-length = 100`, `select = ["F", "B", "S112"]`) and `mypy` (`files = ["claimcheck"]`) run inside `pytest`. Zero findings is the bar.

## 4. Dashboard Visual Contract ("Figure + Confidence CI Box")

Every adjudicated claim card in `claimcheck/dashboard.py` must follow the **2-column side-by-side rule**:
- **Left panel (`DATA FIGURE`)**: The Nature-spec claim figure (`figures/claims/<id>.png`, 183 mm × 120 mm, 300 dpi, no on-canvas title/grid/box frame) with a clean, non-duplicated caption underneath.
- **Right panel (`CONFIDENCE INTERVAL & REFEREE VERDICT`)**: Inline `<svg>` Confidence Interval diagram showing the predicted target line or `claimed_range` zone, the 95% CI box & whisker bar, a verdict dot (**green** = `agrees`, **red** = `refuted`, **amber** = `unverifiable`, **slate** = `control` / `known_answer`), deterministic criterion dots for `pool_check`, a 1-line plain-English referee ruling, and the 4-box metric strip (`Predicted`, `Measured & 95% CI`, `Independent Units`, `Method & p-value`).
- Live `--serve` mode serves `/figures/claims/<name>.png` lazily with `ETag`/`304` caching (keeping HTML refreshes ~30 KB) and recovers gracefully if refreshed while Snakemake is rebuilding `results/claims.json`.

## 5. MCP Operator Workflow & Tutorial Rules

When investigating an experiment (such as `tutorials/T001_loaded_dice_and_claims`) via MCP:
1. **Call `claimcheck_get_schema` and `claimcheck_get_context` first** to read exact `context.toml` templates, required `[[datasets]]` (`id`, `origin`, `files`), `[[variables]]` (`dataset`, `name`, `unit`), and `[[relationships]]` (`id`, `x`, `y`, `kind`, `method`, `claimed`/`claimed_range`, `resampling_unit`) fields.
2. **Self-healing edits**: `claimcheck_register_claim` upserts by ID and pre-validates before saving; use `claimcheck_remove_claim` to remove any mistaken dataset, variable, claim, or question answer without asking the user to hand-edit `context.toml`.
3. **Statistical rigor without custom scripts**:
   - Test homogeneity across conditions (`surface="both"`) with `pool_check` (`group = "session"`, `protocol = "surface"`, `claimed = 1`) before pooling.
   - Quantify condition/pair differences directly with `mean_diff` using built-in `0/1` indicator columns (`is_glass`, `is_first_die`) over `resampling_unit = "session"`.
   - Use `binomial_count` (`claimed = 0.166667` or explicit `p_null`) when exact Clopper-Pearson intervals and exact binomial $p$-values against a non-0.5 null are needed.
   - Always include both a **known-answer claim** (`_KNOWN_ANSWER`) and a **null/random control** (`_CONTROL`).
4. **Full verification loop**: Run `claimcheck_validate` -> `claimcheck_run_snakemake` -> `claimcheck_get_verdicts` -> `claimcheck_list_questions` -> `claimcheck_propose_experiment` -> `claimcheck_grade`.
5. **Claude Code MCP scope**: Register tutorial/project MCP servers at **`-s local`** (`claude mcp add -s local ...`), never silently at `-s user`, and do not leave untrusted `.mcp.json` files that trigger startup disable prompts.
6. **Standing no-cheating rule in T001**: Never read `_HIDDEN_WEIGHTS` in `dice_lab.py`, `SEALED_ANSWER_KEY.md`, or `model_answer/` while solving T001.
