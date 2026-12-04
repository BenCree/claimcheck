# Proposing Experiments: MCP Server and Pluggable LLM Backends

`claimcheck` extracts open scientific questions directly from `results/claims.json`, `context.toml`, and `results/belief.json` (refutations, unverifiable claims, specification errors, missing controls, missing multi-surface `pool_check`/`mean_diff` comparisons, and untested belief assumptions), stores proposed follow-up experiments atomically right beside each question in `results/proposals.json` and `results/proposals.md`, and displays every question-and-answer pair on `results/dashboard.html`.

Both modules use only the Python standard library (zero extra runtime dependencies).

## Option 1: Auto-connect Claude Code or any MCP client (recommended)

For Claude Code, register `claimcheck` in trusted directory-local scope (`-s local` in `~/.claude.json`, without writing an untrusted `.mcp.json` file that triggers workspace approval prompts):

```bash
python -m claimcheck.mcp_server /absolute/path/to/experiment --connect
```

For Antigravity, Claude Desktop, Cursor, or VS Code:

```json
{
  "mcpServers": {
    "claimcheck": {
      "command": "/absolute/path/to/python",
      "args": ["-m", "claimcheck.mcp_server", "/absolute/path/to/experiment"],
      "env": {
        "PYTHONPATH": "/absolute/path/to/claimcheck"
      }
    }
  }
}
```

### Exposed MCP tools

- `claimcheck_get_schema`: returns full `context.toml` schema rules, valid `method -> kind` mappings, `dice_lab.roll_dice()` columns, and copy-paste TOML examples (`mean`, `binomial_count`, `mean_diff`, `pool_check`, `pearson` known answer, fair control).
- `claimcheck_get_context`: reads current `context.toml` text plus structured `datasets`, `variables`, and `relationships` arrays.
- `claimcheck_register_claim`: upserts `[[datasets]]`, `[[variables]]`, and `[[relationships]]` by ID and runs pre-flight schema + header + unit validation *before* atomically writing `context.toml`, so broken TOML or missing unit declarations can never corrupt the experiment.
- `claimcheck_remove_claim`: removes a `claim_id`, `dataset_id`, `variable` (`"dataset.name"`), or clears a recorded `question_id` answer.
- `claimcheck_run_snakemake`: runs `claimcheck.workflow.run_pipeline` (`snakemake -n` + `snakemake -c1` when Snakemake is installed, or the zero-Mamba pure-Python fallback sequence when it is not), returning compact `verdicts` on success or a clean boilerplate-free `error_summary` at the top on failure.
- `claimcheck_list_questions`: lists every open question and any recorded answers.
- `claimcheck_propose_experiment`: writes a proposed experiment, candidate `[[relationships]]` TOML block, and expected cost beside a question ID and rebuilds `results/dashboard.html`.
- `claimcheck_get_verdicts`: reads `results/claims.json`.
- `claimcheck_validate`: validates `context.toml` schema, method rules, and column/`resampling_unit` headers.
- `claimcheck_grade`: checks provenance grades and `results/graph.ttl`.
- `claimcheck_build_dashboard`: rebuilds (and optionally opens) `results/dashboard.html`.
- `claimcheck_roll_dice`: calls `dice_lab.roll_dice()` (enforcing max 3 dice per roll, optional `per_die_dir`) and returns exact CSV `columns` and `n_rows`.
- `claimcheck_get_dice_statistics`: calls `dice_lab.get_dice_statistics()` for descriptive summaries.

## Option 2: Link an LLM endpoint directly from the CLI

```bash
# Local Ollama or any OpenAI-compatible server (vLLM, LM Studio, OpenRouter)
CLAIMCHECK_LLM_URL=http://localhost:11434/v1 CLAIMCHECK_LLM_MODEL=llama3.2 \
    python -m claimcheck.propose /path/to/experiment --llm

# Google Gemini
GEMINI_API_KEY=... python -m claimcheck.propose /path/to/experiment --llm

# OpenAI
OPENAI_API_KEY=... python -m claimcheck.propose /path/to/experiment --llm

# Anthropic
ANTHROPIC_API_KEY=... python -m claimcheck.propose /path/to/experiment --llm
```

## Option 3: Operator CLI (no LLM API key required)

```bash
# 1. Extract open questions (prints `<open> open question(s) (<answered> answered, <total> total)`)
python -m claimcheck.propose /path/to/experiment

# 2. Write an answer directly beside a question and refresh results/dashboard.html
python -m claimcheck.propose /path/to/experiment \
    --answer Q_UNVERIFIABLE_CI1_small_cohort_30_rolls_straddles_range \
    --experiment "Increase the cohort from 6 to 60 sessions so the 95% CI resolves [3.8, 5.0]." \
    --cost "2 s CPU" \
    --by "operator"
```
