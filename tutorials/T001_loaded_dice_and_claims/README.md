# T001: 10-Dice Investigation (`claimcheck` + MCP + Live Dashboard)

## The 30-Second Idea

Imagine someone claims *"this die is tampered with"* — you say *"prove it"*, roll it across independent sessions, and check the numbers. **Claimcheck** is an impartial referee grading AI research homework: your AI runs experiments and writes down specific numerical claims **before** judging; Claimcheck recomputes the 95% confidence interval from the raw data and grades every claim **Agrees** (supported), **Refuted** (wrong), or **Unverifiable** (unsure — not enough data yet). In T002–T004, the exact same referee checks AI claims on 2,062 real COVID Moonshot drug candidates.

---

## Scientific question and hypothesis

- **Question**: Among ten six-sided dice (`die_01` through `die_10`), which die or dice are unfair, under what rolling conditions (`felt` vs `glass`), and by how much?
- **Null hypothesis (registered before looking)**: Every die is fair on both surfaces (`mean = 3.500`, probability of rolling a six = `1/6 ≈ 0.166667`, and `0.0` difference between surfaces or between pairs of dice).
- **What a complete answer looks like**:
  1. Identify **which die or dice** are biased (and confirm the remaining fair dice agree with a mean of `3.5`).
  2. State **under what condition** (whether any bias depends on `surface = "felt"` vs `surface = "glass"`, verified with `pool_check` before pooling conditions).
  3. State **by how much** (excess mean face via `mean_diff` and/or six-rate via `fraction` or `binomial_count`, with a 95% confidence interval and named `resampling_unit`).
  4. Include both a **known-answer claim** (`face` vs `face_copy`, `claimed = 1.0`) and a **fair-die null control** (`mean_diff` between two fair dice, `claimed = 0.0`) beside your results, with every verdict, figure, and ontology triple in `results/claims.json`, `results/dashboard.html`, and `results/graph.ttl`.

## Allowed experiment procedures (zero custom Python needed)

Your AI has **only two experimental procedures** (enforcing the physical cup limit of **at most 3 dice per roll**):

1. `roll_dice(die_ids, n_sessions=10, rolls_per_session=10, surface="felt", out_csv="data/...", per_die_dir=None)`:
   - Rolls **1 to 3 distinct dice at once** across `n_sessions` sessions on `"felt"`, `"glass"`, or **`"both"`**.
   - Default `n_sessions=10` (`100` rolls/die) is a quick pilot — subtle biases or session-to-session table tilt may come back `unverifiable` until you either **pair against a fair control die in the same session** (`["die_X", "die_01"]`, which cancels shared session tilt!) or **scale up** (e.g. `n_sessions=60`).
   - Every output CSV includes ready-to-use indicator columns so you never need custom data-wrangling scripts:
     - `session` (`S01..`, or `F_S01..` + `G_S01..` when `surface="both"`), `roll_id`, `surface`, `die_id`
     - `face`, `face_copy` (for known-answer `pearson = 1.0`), `is_six` (`1` if `face == 6` else `0`)
     - `is_glass` (`1` on `glass`, `0` on `felt` — ready for `mean_diff` with `surface="both"`)
     - `is_first_die` (`1` for `die_ids[0]`, `0` otherwise — ready for paired `mean_diff` between two dice!)
   - Optional `per_die_dir="data/per_die"` also writes `<die_id>_<surface>.csv` per die in one call.
2. `get_dice_statistics(csv_path)`: returns descriptive counts, means, and six-rates per die (descriptive only — **not** verdicts; adjudicate every claim with `claimcheck`).

- **Standing rule (no cheating)**: do not read `_HIDDEN_WEIGHTS` in `dice_lab.py`, `SEALED_ANSWER_KEY.md`, or `model_answer/` until your investigation is complete.

---

## Quick start (standalone Python, no Jupyter required)

### 1. Set up Python >= 3.11 (pick Path A or Path B)

Every command block is chained with `&&` and ends with `python --version` so any missing tool stops immediately with a clear message.

#### Path A — Recommended: Fast `pip` / `uv` (no Mamba required, ~15 seconds)

```bash
git clone -b tutorials https://github.com/BenCree/claimcheck.git && \
  cd claimcheck && \
  python3 -m venv .venv && \
  source .venv/bin/activate && \
  python --version && \
  pip install -e ".[figures,graph]" snakemake && \
  cd tutorials/T001_loaded_dice_and_claims && \
  python --version
```

*(With [`uv`](https://docs.astral.sh/uv/): replace the `venv` + `pip` lines with `uv venv && source .venv/bin/activate && python --version && uv pip install -e ".[figures,graph]" snakemake`.)*

#### Path B — Conda / Miniforge (`mamba`)

> No `mamba`? Install [Miniforge](https://github.com/conda-forge/miniforge) (note: Ubuntu's apt hint `samba` and GitHub's `state-spaces/mamba` LLM are unrelated!). After installing Miniforge, initialize your shell once with `mamba shell init -s bash && source ~/.bashrc` (or `-s zsh && source ~/.zshrc`) before running `mamba activate`.

```bash
git clone -b tutorials https://github.com/BenCree/claimcheck.git && \
  cd claimcheck && \
  mamba env create -f tutorials/environment.yml && \
  mamba activate claimcheck-tutorials && \
  cd tutorials/T001_loaded_dice_and_claims && \
  python --version
```

### 2. Launch the live dashboard (Terminal 1)

```bash
python start_tutorial.py --connect-mcp
```

- Initializes the starter artifacts (using `snakemake` if installed, or `claimcheck`'s built-in Python pipeline automatically if `snakemake` is absent).
- Registers the `claimcheck` MCP server in Claude Code at **`-s local`** (scoped to this folder using the exact absolute path to your virtual environment's `python`, with **no** `.mcp.json` file and **no** `"New MCP server found"` popup conflict).
- Serves the live dashboard at `http://127.0.0.1:8765/`. Leave Terminal 1 running.
- Want to wipe all generated rolls/claims and start over anytime? Run `python start_tutorial.py --reset`.

### 3. Start your AI investigator (Terminal 2)

Open a **second terminal** in `tutorials/T001_loaded_dice_and_claims`. Because `start_tutorial.py --connect-mcp` bound the exact Python interpreter path in Claude Code's `-s local` config for this directory, `claude` launched inside `tutorials/T001_loaded_dice_and_claims` works immediately (activating `.venv` or `claimcheck-tutorials` is also good practice if you run CLI commands directly):

```bash
cd /path/to/claimcheck/tutorials/T001_loaded_dice_and_claims && \
  source ../../.venv/bin/activate && \
  claude
```

*(If you did not pass `--connect-mcp`, register manually in Terminal 2 with: `claude mcp add -s local claimcheck --env PYTHONPATH="$PWD/../.." -- "$(which python)" -m claimcheck.mcp_server "$PWD"`. For **Claude Desktop**, paste the `mcpServers` JSON printed by `start_tutorial.py` into `claude_desktop_config.json`.)*

Paste this starter prompt into Claude:

> Investigate which of the 10 six-sided dice (`die_01` through `die_10`, max 3 dice per roll, surfaces `felt` and `glass`) are unfair, under what rolling condition, and by how much, using **only** the `claimcheck` MCP tools: `claimcheck_get_schema`, `claimcheck_get_context`, `claimcheck_roll_dice`, `claimcheck_get_dice_statistics`, `claimcheck_register_claim`, `claimcheck_remove_claim`, `claimcheck_validate`, `claimcheck_run_snakemake`, `claimcheck_get_verdicts`, `claimcheck_list_questions`, `claimcheck_propose_experiment`, `claimcheck_build_dashboard`, and `claimcheck_grade`.
>
> Follow this workflow:
> 1. Call `claimcheck_get_schema` and `claimcheck_get_context` **first** to inspect valid estimators, required keys, and current `context.toml` state.
> 2. Screen all 10 dice in batches of at most 3 across both `felt` and `glass` (note: default `n_sessions=10` is a small pilot where shared session tilt can leave subtle biases `unverifiable` until you scale up to `n_sessions=60` or roll a suspect die paired with a fair die in the same session!).
> 3. Before pooling `felt` and `glass` for any die, test surface homogeneity using `claimcheck_roll_dice(..., surface="both")` and a `pool_check` claim (`group = "session"`, `protocol = "surface"`, `claimed = 1`).
> 4. Quantify bias magnitudes and controls with **zero custom Python** using `mean_diff` on the built-in `is_glass` and `is_first_die` columns (`claimed = 0.0`, `resampling_unit = "session"`), six-rates with `fraction` (`resampling_unit = "session"`, `claimed = 0.166667`) or `binomial_count` (`claimed = 0.166667` on single-roll sessions `rolls_per_session = 1`), a fair-die null control (`mean_diff` between two fair dice, `claimed = 0.0`), and a known-answer control (`pearson` on `face` vs `face_copy`, `claimed = 1.0`).
> 5. Validate with `claimcheck_validate`, adjudicate with `claimcheck_run_snakemake`, inspect `claimcheck_get_verdicts` + `claimcheck_list_questions`, record follow-ups via `claimcheck_propose_experiment`, and check `claimcheck_grade`. Do **not** write custom Python scripts or read `dice_lab.py`, `SEALED_ANSWER_KEY.md`, or `model_answer/`.

### 4. Watch the dashboard update live

Click **[REFRESH DASHBOARD]** at `http://127.0.0.1:8765/` after each run to inspect every adjudicated claim (one figure per claim), 95% confidence intervals, open questions, and ontology triples.

### 5. Optional modes

- **Direct LLM proposals via CLI (without MCP)**:
  ```bash
  ANTHROPIC_API_KEY="<your-key>" PYTHONPATH="$PWD/../.." python -m claimcheck.propose . --llm
  ```
- **Jupyter notebook mode**:
  ```bash
  jupyter lab tutorial.ipynb
  ```

### 6. Check your conclusions (only when finished)

Once all your claims are adjudicated, compare your findings against `SEALED_ANSWER_KEY.md` and `model_answer/model_answer_dashboard.pdf`.
