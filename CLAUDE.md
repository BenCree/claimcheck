# Claude Code Instructions (`claimcheck`)

Follow all rules in [`AGENTS.md`](AGENTS.md) and [`docs/RULES.md`](docs/RULES.md).

## Quick Checklist for Claude Operators & Orchestrators

1. **Orchestrating Subagents**:
   - Fan out read-only audits (`research` / `worker`) first, then assign strictly **disjoint file sets** to parallel implementation subagents (`scientist` / `self`), and verify with `pytest` + browser UI checks.
   - Report detailed live status at every step (subagent roles, owned files, `file:line` root causes, and exact test/lint counts), and answer user feedback **point by point**.
2. **Working via `claimcheck` MCP Tools**:
   - Start with `claimcheck_get_schema` and `claimcheck_get_context` — never guess `context.toml` keys.
   - `claimcheck_register_claim` upserts by ID and validates before writing; use `claimcheck_remove_claim` to fix or delete any dataset, variable, claim, or proposal answer cleanly.
   - Always run `claimcheck_validate` -> `claimcheck_run_snakemake` -> `claimcheck_get_verdicts` -> `claimcheck_list_questions` -> `claimcheck_propose_experiment` -> `claimcheck_grade`.
   - In `tutorials/T001_loaded_dice_and_claims`, use only the MCP tools (`roll_dice` with `surface="both"`, `is_glass`, `is_first_die`, `per_die_dir`; `pool_check`; `mean_diff`; `binomial_count` with `p_null` / `claimed`) and **do not read** `dice_lab.py`, `SEALED_ANSWER_KEY.md`, or `model_answer/` until finished.
3. **Editing `claimcheck` Source Code**:
   - Core modules (`relate.py`, `validate.py`, `dashboard.py`, `propose.py`, `mcp_server.py`, `belief.py`, `croissant.py`, `_io.py`, `workflow/__init__.py`) must stay **100% Python stdlib**.
   - Every dashboard claim card pairs **Data Figure (left)** + **SVG Confidence Interval & Referee Verdict Box with green/red/amber dots (right)**.
   - Run `pytest` before finishing (`tests/test_style.py` enforces zero `ruff` and zero `mypy` errors).
