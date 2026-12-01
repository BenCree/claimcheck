# T001: 10-Dice Investigation (`claimcheck` + MCP + Live Dashboard)

## Scientific question and hypothesis

- **Question**: Among ten six-sided dice (`die_01` through `die_10`), which die or dice are unfair, under what rolling conditions (`felt` vs `glass`), and by how much?
- **Null hypothesis (registered before looking)**: Every die is fair on both surfaces (mean = `3.500`, probability of rolling a six = `1/6`, and zero difference between surfaces or between pairs of dice).
- **What a complete answer looks like**:
  1. Identify **which die or dice** are biased (and confirm the fair dice agree with a mean of 3.500).
  2. State **by how much** (excess mean die number and/or six-rate, with a 95% confidence interval and named resampling unit).
  3. State **under what condition** (whether any bias depends on `surface = "felt"` vs `surface = "glass"`, verified with `pool_check` before pooling conditions).
  4. Include both a **known-answer claim** and a **fair-die null control** beside your results, with every verdict, figure, and ontology triple in `results/claims.json`, `results/dashboard.html`, and `results/graph.ttl`.

## What the experiments are and how they are run

- **Allowed experiment procedures (only these two)**:
  1. `roll_dice(die_ids, n_sessions=60, rolls_per_session=10, surface="felt", out_csv="data/...")`: rolls **1 to 3 dice at once** (instrument limit: max 3 dice per call) across `n_sessions` sessions on `"felt"` or `"glass"` and writes a CSV table.
  2. `get_dice_statistics(csv_path)`: returns descriptive counts, means, and six-rates per die (descriptive only, not verdicts).
- **How they are run**: You connect your LLM (e.g. Claude) to the `claimcheck` MCP server (`python -m claimcheck.mcp_server .`). Your LLM designs each experiment, calls `claimcheck_roll_dice` and `claimcheck_get_dice_statistics`, registers pre-specified claims in `context.toml` via `claimcheck_register_claim`, and executes Snakemake via `claimcheck_run_snakemake` to adjudicate claims, render one figure per claim, update `results/graph.ttl`, and populate `results/dashboard.html`.
- **Standing rule (no cheating)**: do not read `_HIDDEN_WEIGHTS` in `dice_lab.py`, `SEALED_ANSWER_KEY.md`, or `model_answer/` until your investigation is complete.

## Quick start (standalone Python, no Jupyter required)

1. **Clone the repository and create the Python 3.12 environment**:
   ```bash
   git clone -b tutorials https://github.com/BenCree/claimcheck.git
   cd claimcheck
   mamba env create -f tutorials/environment.yml
   mamba activate claimcheck-tutorials
   cd tutorials/T001_loaded_dice_and_claims
   ```

2. **Launch the live dashboard**:
   ```bash
   python start_tutorial.py
   ```
   `start_tutorial.py` runs `snakemake -n all` and `snakemake -c1 all`, prints your machine-local MCP setup commands, and serves the live dashboard at `http://127.0.0.1:8765/` (auto-opening in your browser when a display is present). Leave this terminal running.

3. **Connect Claude via the `claimcheck` MCP server** (in a second terminal):
   - **Claude Code (CLI)**:
     ```bash
     claude mcp add -s user claimcheck --env PYTHONPATH="$PWD/../.." -- "$(which python)" -m claimcheck.mcp_server "$PWD"
     ```
     Start `claude` and give it this prompt:
     > Use only the `claimcheck` MCP tools (`claimcheck_roll_dice`, `claimcheck_get_dice_statistics`, `claimcheck_register_claim`, `claimcheck_run_snakemake`, `claimcheck_list_questions`, `claimcheck_propose_experiment`) to answer which of the 10 dice (`die_01` to `die_10`, max 3 dice per roll, surfaces `felt` and `glass`) are unfair, under what condition, and by how much, with 95% CIs and controls. Do not read `dice_lab.py`, `SEALED_ANSWER_KEY.md`, or `model_answer/`.
   - **Claude Desktop**: paste the `mcpServers` JSON printed by `start_tutorial.py` into `claude_desktop_config.json`, restart Claude Desktop, and send the same prompt.

4. **Watch the dashboard update live**:
   Click **[REFRESH DASHBOARD]** at `http://127.0.0.1:8765/` after each run to view new claims (one figure per claim), 95% intervals, and open questions.

5. **Optional: direct Anthropic API proposals (without MCP)**:
   ```bash
   ANTHROPIC_API_KEY="<your-key>" PYTHONPATH="$PWD/../.." python -m claimcheck.propose . --llm
   ```

6. **Optional: Jupyter notebook mode**:
   ```bash
   jupyter lab tutorial.ipynb
   ```

7. **Check your conclusions (only when finished)**:
   Compare your results against `SEALED_ANSWER_KEY.md` and the complete worked solution in `model_answer/model_answer_dashboard.pdf`.
