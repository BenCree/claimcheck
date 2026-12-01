# Proposing Experiments: MCP Server and Pluggable LLM Backends

`claimcheck` extracts open scientific questions directly from `results/claims.json` and `results/belief.json` (refutations, unverifiable claims, specification errors, missing controls, and untested belief assumptions), stores proposed follow-up experiments right beside each question in `results/proposals.json` and `results/proposals.md`, and displays every question-and-answer pair on `results/dashboard.html`.

Both modules use only the Python standard library (zero extra dependencies).

## Option 1: Connect any MCP client (recommended for operators)

Add `claimcheck.mcp_server` to Antigravity, Claude Desktop, Claude Code, Cursor, or VS Code:

```json
{
  "mcpServers": {
    "claimcheck": {
      "command": "python",
      "args": ["-m", "claimcheck.mcp_server", "/absolute/path/to/experiment"]
    }
  }
}
```

Exposed MCP tools:
- `claimcheck_list_questions`: lists every open question and any existing answers.
- `claimcheck_propose_experiment`: writes a proposed experiment, candidate `[[relationships]]` TOML block, and expected cost directly beside a question ID and rebuilds `results/dashboard.html`.
- `claimcheck_get_verdicts`: reads `results/claims.json`.
- `claimcheck_validate`: checks column and `resampling_unit` references in `context.toml`.
- `claimcheck_grade`: checks provenance grades and `results/graph.ttl`.
- `claimcheck_build_dashboard`: rebuilds (and optionally opens) `results/dashboard.html`.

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
# 1. Extract open questions
python -m claimcheck.propose /path/to/experiment

# 2. Write an answer directly beside a question and refresh results/dashboard.html
python -m claimcheck.propose /path/to/experiment \
    --answer Q_UNVERIFIABLE_CI1_small_cohort_30_rolls_straddles_range \
    --experiment "Increase the cohort from 6 to 60 sessions so the 95% CI resolves [3.8, 5.0]." \
    --cost "2 s CPU" \
    --by "operator"
```
