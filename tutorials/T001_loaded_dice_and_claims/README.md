# T001: 10-Dice Investigation (`claimcheck` + MCP + Live Dashboard)

Investigate 10 six-sided dice (`die_01` to `die_10`) across two rolling surfaces (`felt` and `glass`) using only two allowed experiment functions: `roll_dice()` (at most **3 dice per call**) and `get_dice_statistics()`. You start with an empty dashboard; your LLM connects through the `claimcheck` MCP server to run experiments, register claims in `context.toml`, execute Snakemake, and populate `results/dashboard.html` (one figure per claim) and `results/graph.ttl`.

**Standing rule (no cheating)**: do not read `_HIDDEN_WEIGHTS` in `dice_lab.py`, `SEALED_ANSWER_KEY.md`, or `model_answer/` until your investigation is complete.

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
     claude mcp add claimcheck -e PYTHONPATH="$PWD/../.." -- "$(which python)" -m claimcheck.mcp_server "$PWD"
     ```
     Start `claude` and give it this prompt:
     > Use only the `claimcheck` MCP tools (`claimcheck_roll_dice`, `claimcheck_get_dice_statistics`, `claimcheck_register_claim`, `claimcheck_run_snakemake`, `claimcheck_list_questions`, `claimcheck_propose_experiment`) to investigate the 10 dice (`die_01` to `die_10`, max 3 dice per roll, surfaces `felt` and `glass`). Do not read `dice_lab.py`, `SEALED_ANSWER_KEY.md`, or `model_answer/`.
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
