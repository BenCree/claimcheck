# Open questions, and a language model that helps with them

`python -m claimcheck.propose <folder>`, which the workflow runs too, lists what the results leave open: refuted and
unverifiable claims, a missing control, assumptions that nobody has tested. The dashboard, `results/proposals.json` and
`results/proposals.md` show the list.
Beside each question stands the experiment that would answer it, once you or a language model have written one.

## Connect an AI assistant

MCP (Model Context Protocol) is how an assistant calls other programs. For Claude Code:

```bash
python -m claimcheck.mcp_server /absolute/path/to/experiment --connect
```

This registers the server for that folder, in `~/.claude.json`. For a folder in a git repository, Claude Code takes the
whole repository, so connect again when you change to another experiment in it. An older registration with the same
name is replaced, at local, user and project scope. It writes no `.mcp.json`, which Claude Code would ask you to trust.

Claude Desktop, Cursor, VS Code, Antigravity and others take an entry like this in their own settings. Some name the
outer key differently:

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

The `env` part is for a checkout. Leave it out if claimcheck is installed.

### The tools

- `claimcheck_init_project`: starts a project, as `python -m claimcheck.scaffold` does.
- `claimcheck_get_schema`: the rules for `context.toml`, the `kind` of each method, and blocks to copy.
- `claimcheck_get_context`: `context.toml` as text, and as lists of datasets, columns and claims.
- `claimcheck_register_claim`: adds or replaces datasets, columns and claims. A block with an error is refused, and
  so is a claim on a column without a unit.
- `claimcheck_remove_claim`: takes out a claim, a dataset, a column (`"dataset.name"`) or an answer.
- `claimcheck_validate`: checks `context.toml` against the files, before anything is computed.
- `claimcheck_run_snakemake`: runs the workflow, with or without Snakemake, and returns each verdict with its reason
  (`why`) and the `warnings`.
- `claimcheck_get_verdicts`: the content of `results/claims.json`.
- `claimcheck_grade`: the [grade](REFERENCE.md#grading) of each file, and whether `results/graph.ttl` is there.
- `claimcheck_build_dashboard`: builds `results/dashboard.html`, and opens it if asked.
- `claimcheck_list_questions`: the open questions and the answers.
- `claimcheck_propose_experiment`: writes an experiment beside a question, and a claim to test it.
- `claimcheck_log_subagent`: writes down what a subagent was asked to do and which files it may write.
- `claimcheck_roll_dice`: rolls up to 3 dice of the first tutorial into a CSV.
- `claimcheck_get_dice_statistics`: counts and means of such a CSV, not verdicts.

The last two are for the [first tutorial](../tutorials/T001_loaded_dice_and_claims/README.md). An assistant sees them
only if the folder of the server has a `dice_lab.py`.

## Ask a model from the command line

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

`CLAIMCHECK_LLM_URL`, `CLAIMCHECK_LLM_MODEL` and `CLAIMCHECK_LLM_API_KEY` describe one provider: the one named in
`CLAIMCHECK_LLM_PROVIDER` (`openai`, `ollama`, `gemini` or `anthropic`), else an OpenAI-compatible server if there is
an address, else the first of OpenAI, Gemini and Anthropic whose own key is set.

The model gets the project's name, the question and the numbers of its claim, and no data file. Each answer is saved
as it arrives. If a request fails, the command says how many it saved and exits with status 1: run it again for the
rest.

### The same from the dashboard page

`[ASK LLM]` on the page of `claimcheck-dashboard <dir> --serve` sends a question of yours with all claims and
verdicts, and shows the reply without saving it. If you pick the provider that the settings above describe, an empty
model or address box stands for them. Any other provider gets its own address, its default model and its own key. A
key from the environment is never sent to an address typed in the page: type its key beside it. `Claude Code CLI`
needs no key, and runs in the project folder, where it can read your files.

## Write an answer yourself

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

An answer is kept as long as its question is open.
