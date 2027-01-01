"""Start a project from one or more CSV files.

Most of claimcheck reads a `context.toml`. This writes the first one, and the files around it:

    context.toml    one block for each file, and one for each column
    data/           copies of your files, so that the project has everything in it
    Snakefile       the steps to run
    README.md       how to run them, and what is still missing

    python -m claimcheck.scaffold my_project measurements.csv
    python -m claimcheck.scaffold --init my_project              # there are no data yet

What the data say is filled in: the type of each column, how many rows and values there are, and the digest of every
file. Two things are left to you. The unit of a column is not guessed, because a wrong guess would look like a fact.
And no claim is written, because a CSV does not say what anybody claimed about it.

A project also gets files for several AI agents that share the work: a `[research]` block, `AGENTS.md` and the folder
`research/`. If you start from CSV files, `--no-multi-agent` leaves them out.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import shlex
import shutil
import tomllib
from collections.abc import Iterable
from pathlib import Path

from claimcheck._io import atomic_write_text, command
from claimcheck.croissant import _data_type
from claimcheck.datasets import sha256
from claimcheck.exceptions import ScaffoldError

__all__ = [
    "AGENTS_MD",
    "README",
    "REQUIRED_BRIEF_FIELDS",
    "RESEARCH_SCHEMA_VERSION",
    "RESEARCH_SOURCE_URL",
    "SNAKEFILE",
    "ScaffoldError",
    "build_context",
    "build_research_plan",
    "build_research_toml",
    "init_project",
    "scaffold",
]

#: The types of columns that hold only numbers. A note about the missing unit goes to these only.
_NUMERIC = ("sc:Integer", "sc:Float")

#: The name of the form that `[research]` has, and the article that it follows.
RESEARCH_SCHEMA_VERSION = "anthropic-multi-agent-research-v1"
RESEARCH_SOURCE_URL = "https://www.anthropic.com/research/multi-agent-research-system"
#: What a subagent has to be told: what to find out, in which form to hand it over, what to use, and which files it
#: may write.
REQUIRED_BRIEF_FIELDS = (
    "objective",
    "output_format",
    "tools_and_sources",
    "task_boundaries",
)


def _toml_str(s: str) -> str:
    """The text in double quotes for a TOML file, with quotes, backslashes and control characters escaped."""
    # JSON escapes them the same way, all but the character 127.
    return json.dumps(str(s), ensure_ascii=False).replace("\x7f", "\\u007f")


def _slug(s: str) -> str:
    """The text as an id: in lower case, with `_` for what is no letter or digit. If nothing is left, `dataset`."""
    out = "".join(c if (c.isalnum() or c == "_") else "_" for c in str(s).lower())
    return out.strip("_") or "dataset"


def _read(path: Path) -> tuple[list[str], int, dict[str, int]]:
    """The header of a CSV file, the number of its rows, and how many values each column has.

    A file that would make a broken or a misleading project is refused.
    """
    try:
        with path.open(newline="", encoding="utf-8-sig") as fh:
            reader = csv.reader(fh)
            header = next(reader)
            rows = [r for r in reader if any(c.strip() for c in r)]
    except StopIteration:
        raise ScaffoldError(f"{path.name} is empty — there is nothing to describe.") from None
    except UnicodeDecodeError as e:
        raise ScaffoldError(f"{path.name} is not UTF-8 text ({e}). Save it as UTF-8 first.") from None

    if not header:
        raise ScaffoldError(f"{path.name} has no columns; it may not be a CSV.")
    # claimcheck only reads tables with commas. With another separator the whole first line is the name of one column.
    if len(header) == 1 and any(c in header[0] for c in ("\t", ";", "|")):
        raise ScaffoldError(
            f"{path.name} parses as ONE column named {header[0][:60]!r}, so it "
            f"is not comma-separated. `claimcheck.datasets` reads with "
            f"`csv.DictReader`'s default dialect and would see the same single "
            f"column. Convert it to CSV first."
        )
    # `relate` does not count the space in "id, value" as part of the name either.
    header = [c.strip() for c in header]
    blank = [i for i, c in enumerate(header) if not c]
    if blank:
        raise ScaffoldError(
            f"{path.name} has a blank column name at position "
            f"{', '.join(str(i + 1) for i in blank)}. A variable with no name "
            f"cannot be referred to in a claim; name it or drop the column."
        )
    dupes = sorted({c for c in header if header.count(c) > 1})
    if dupes:
        raise ScaffoldError(
            f"{path.name} repeats the column name(s) {', '.join(dupes)}. Give each column a name of its own."
        )
    if not rows:
        raise ScaffoldError(
            f"{path.name} has a header and no data rows, so there is nothing "
            f"to describe. A project scaffolded from it would carry variables "
            f"about an empty table."
        )

    # A row can be shorter than the header. Its last columns are empty then.
    filled = {c: 0 for c in header}
    for r in rows:
        for c, v in zip(header, r, strict=False):
            if str(v).strip():
                filled[c] += 1
    return header, len(rows), filled


def _dataset_id(path: Path, taken: set[str]) -> str:
    """An id for a file, made from its name. If another file has it already, a number is added."""
    base = _slug(path.stem)
    out, n = base, 2
    while out in taken:
        out, n = f"{base}_{n}", n + 1
    return out


def _variables(
    ds_id: str, rel: str, header: list[str], n_rows: int, filled: dict[str, int], types: dict[str, str]
) -> list[str]:
    """One `[[variables]]` block for each column, with a note where something is missing. No unit is guessed.

    The note is a sentence and not a commented-out `unit = ""`, which somebody could switch on without thinking.
    """
    lines: list[str] = []
    for col in header:
        t = types[col]
        about = f"{t}, inferred from {filled[col]} of {n_rows} non-empty value(s) in {rel}."
        lines += [
            "[[variables]]",
            f"dataset = {_toml_str(ds_id)}",
            f"name = {_toml_str(col)}",
            f"description = {_toml_str(about + ' Replace this with what the column means.')}",
        ]
        if filled[col] == 0:
            lines.append(
                f"# EMPTY: 0 of the {n_rows} rows carry a value, so a claim about it comes back as `unverifiable`."
            )
        elif t in _NUMERIC:
            lines.append('# NO UNIT DECLARED. Add one, such as unit = "kJ/mol", or "1" for a number without a unit.')
        lines.append("")
    return lines


def _relationship_template(datasets: list[dict]) -> list[str]:
    """A first claim to fill in, commented out, with real columns of the data in it.

    With one file it is about two of its columns, and otherwise about a column of the first file and one of the second.
    """
    first, *more = datasets
    second = more[0] if more else first
    shared = [c for c in first["header"] if more and c in second["header"]]

    # A column that both files have says which sample a row is about, or which repeat. The claim is about another one,
    # if there is one. `relate` would refuse it for y anyway, because after the join its name would mean two things.
    def numbers(d: dict) -> list[str]:
        found = [c for c in d["header"] if d["types"][c] in _NUMERIC]
        return [c for c in found if c not in shared] or found

    xs = numbers(first)
    ys = numbers(second) if more else xs[1:]
    x = f"{first['id']}.{xs[0] if xs else 'column_x'}"
    y = f"{second['id']}.{ys[0] if ys else 'column_y'}"

    about_join, join = [], []
    if shared:
        about_join = [
            "# x and y are in two files, so `join` names a column that both have. It must identify a row; if you have",
            "# repeats, average them first.",
        ]
        join = [f"# join = {_toml_str(shared[0])}"]
    elif more:
        about_join = ["# x and y are in two files. `join` needs a column that both have, and these two have none yet."]
        join = ['# join = "?"']
    return [
        "# No claim is written yet, because a CSV does not say what anybody claimed. Remove the # below and put in",
        "# your number. If rows belong together, such as the samples of one batch, add the column that says so, as",
        '# in resampling_unit = "batch". Without it every row counts as independent.',
        *about_join,
        "#",
        "# [[relationships]]",
        '# id = "my_claim"           # its name, for good: the first run writes it into verdicts.jsonl',
        f"# x = {_toml_str(x)}",
        f"# y = {_toml_str(y)}",
        *join,
        '# kind = "correlation"',
        '# method = "pearson"        # or "spearman", which compares the order and not the values',
        "# claimed = 0.0             # your number",
        '# evidence = { source = "where the claim comes from, such as a paper", locator = "page or figure" }',
        "",
    ]


def build_research_toml() -> list[str]:
    """The lines of the `[research]` block, which says how several AI agents share the work of a project.

    The best-practice checks of `multi_agent_research` read it.
    """
    brief_list = "[" + ", ".join(_toml_str(f) for f in REQUIRED_BRIEF_FIELDS) + "]"
    return [
        "# " + "-" * 74,
        "# MULTI-AGENT RESEARCH WORKFLOW (Anthropic orchestrator-worker best practices)",
        "# README.md says how to check a project against them.",
        "# " + "-" * 74,
        "[research]",
        f"schema = {_toml_str(RESEARCH_SCHEMA_VERSION)}",
        f"source = {_toml_str(RESEARCH_SOURCE_URL)}",
        'pattern = "orchestrator-worker"',
        'memory = "research/plan.md"',
        'subagent_log = "research/subagents.jsonl"',
        'artifacts_dir = "data"',
        'citation_gate = "results/claims.json"',
        "primary_sources_only = true",
        "require_controls = true",
        "require_known_answer = true",
        "max_parallel_subagents = 5",
        "min_parallel_tools = 3",
        "",
        "[research.roles.lead_researcher]",
        'decides = "strategy, effort tier, subagent decomposition, synthesis, stop/iterate"',
        'never_decides = "statistical verdicts or values without claimcheck recomputation"',
        'persists_plan_to = "research/plan.md"',
        "",
        "[research.roles.subagent]",
        'decides = "search queries, interleaved tool evaluation, artifact writing in owned paths"',
        'never_decides = "scope outside task_boundaries or final citations/verdicts"',
        f"required_brief_fields = {brief_list}",
        'handoff = "filesystem"',
        "",
        "[research.roles.citation_agent]",
        'decides = "claim-to-source attribution, evidence locators, end-state verification"',
        'never_decides = "new hypotheses or editing pre-registered predictions"',
        'verifies = ["claimcheck.validate", "claimcheck.relate", "claimcheck.scrutiny", "claimcheck.grading"]',
        "",
        "[research.effort_scaling.simple]",
        "max_agents = 1",
        "min_tool_calls = 3",
        "max_tool_calls = 10",
        'when = "Single fact-finding or one focused claim check."',
        "",
        "[research.effort_scaling.comparison]",
        "min_subagents = 2",
        "max_subagents = 4",
        "min_tool_calls_per_subagent = 10",
        "max_tool_calls_per_subagent = 15",
        'when = "Direct comparison across 2-4 conditions, baselines, or sources."',
        "",
        "[research.effort_scaling.complex]",
        "min_subagents = 5",
        "max_subagents = 15",
        "wave_size = 5",
        "min_tool_calls_per_subagent = 10",
        "max_tool_calls_per_subagent = 25",
        'when = "Breadth-first multi-source investigation exceeding one context window."',
        "",
    ]


def build_research_plan(name: str, datasets: list[dict]) -> str:
    """The text of `research/plan.md`, where the leading agent writes down its plan before it hands out work.

    `datasets` is as for `build_context`.
    """
    if datasets:
        ds_lines = "\n".join(
            f"- `{d['id']}` (`{d['rel']}`, {d['n_rows']} rows, {len(d['header'])} cols)" for d in datasets
        )
    else:
        ds_lines = "- *(none yet — stage artifacts in `data/` via subagents or rules)*"
    return (
        f"# Research Plan: {name}\n\n"
        f"> Schema: `{RESEARCH_SCHEMA_VERSION}` · Source: {RESEARCH_SOURCE_URL}\n"
        "> Persist the plan here before spawning subagents so context truncation (>200k tokens)\n"
        "> never loses the strategy, boundaries, or pre-registered hypotheses.\n\n"
        "## Research Question & Effort Tier\n\n"
        "- **Question:** *(state the question and what outcome answers it either way)*\n"
        "- **Effort tier:** `simple` | `comparison` | `complex` *(pick one)*\n"
        "- **Token economics:** single-agent loops typically use ~4× chat tokens and multi-agent\n"
        "  systems ~15× chat tokens; justify parallel fan-out by task value and independence.\n\n"
        "## Pre-Registered Lab-Book Plan\n\n"
        "Complete these six lines before running experiments or viewing answers:\n\n"
        "1. **Question & decision rule:** *(what confirms or refutes the prediction)*\n"
        "2. **Files, rows & independent unit (`resampling_unit`):**\n"
        f"{ds_lines}\n"
        "3. **Method & estimator choices:** *(exact `claimcheck.relate` method and alternatives)*\n"
        "4. **Named controls:** *(include both `_CONTROL` and `_KNOWN_ANSWER` claims)*\n"
        "5. **Units & sign conventions:** *(UDUNITS-2 unit per column; higher = ?)*\n"
        "6. **Expected cost:** *(wall time, CPU/GPU, and tool-call budget)*\n\n"
        "## Subagent Decomposition & Disjoint Boundaries\n\n"
        "Every subagent logged in `research/subagents.jsonl` must declare all four brief fields\n"
        "(`objective`, `output_format`, `tools_and_sources`, `task_boundaries`) and own strictly\n"
        "disjoint paths inside any parallel wave.\n\n"
        "| id | wave | effort_tier | objective | output_format | tools_and_sources "
        "| owned_paths | excluded_paths | max_tool_calls |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| *(none logged yet)* | | | | | | | | |\n\n"
        "## Phase Summaries & Checkpoints\n\n"
        "Summarize each completed wave here before launching the next wave or handing off to a\n"
        "fresh subagent context. Durable execution checkpoints live in Snakemake's\n"
        "`.snakemake/metadata/` store.\n\n"
        "- **Wave 0 (Init):** Project initialised with `[research]` schema and external memory.\n\n"
        "## Citation & End-State Verification Checklist\n\n"
        "- [ ] Every `[[relationships]]` block has `[relationships.evidence]` with `source`,\n"
        "  `locator`, and `extracted_by` pointing at a primary source or exact rule/file.\n"
        "- [ ] Every `manual` dataset records `source`, `retrieved`, and `sha256`.\n"
        "- [ ] Both a `_CONTROL` claim and a `_KNOWN_ANSWER` claim are registered.\n"
        "- [ ] `python -m claimcheck.validate . --check` exits 0.\n"
        "- [ ] `snakemake -c1 --forcerun check_claims` completes with `.snakemake/metadata` checkpoints.\n"
        "- [ ] `python -m claimcheck.scrutiny .` reports no unresolved `prose_conflict`,\n"
        "  `refuted_control`, or `cannot_fail` defects.\n"
        "- [ ] `python -m claimcheck.grading .` verifies quotable outputs and `results/graph.ttl`.\n"
        "- [ ] The check of this workflow, at the end of `README.md`, exits 0.\n"
    )


#: What a new project tells the AI agents that work in it.
AGENTS_MD = """# Multi-Agent Research Instructions

This project follows Anthropic's orchestrator-worker research workflow
(https://www.anthropic.com/research/multi-agent-research-system) with `claimcheck`
as the impartial statistical referee.

## Orchestrator-Worker Loop

1. **LeadResearcher (Plan & Persist):**
   - Inspect available tools and schema first (`claimcheck_get_schema`, `claimcheck_get_context`).
   - Use extended thinking to decompose the question, pick an effort tier (`simple`,
     `comparison`, or `complex`), and persist the plan to `research/plan.md` before delegating.
2. **Parallel Subagents (Explore & Write Artifacts):**
   - Spawn `3-5` subagents in parallel per wave for breadth-first tasks (never sequentially when
     independent), and invoke `3+` independent tool calls in parallel inside each subagent.
   - Give every subagent all four brief fields in `research/subagents.jsonl` (via
     `claimcheck_log_subagent`): `objective`, `output_format`, `tools_and_sources`, and
     `task_boundaries` (`owned_paths`, `excluded_paths`, `max_tool_calls`).
   - **Start wide, then narrow down:** begin with short, broad queries to map the landscape,
     evaluate results with interleaved thinking, and progressively narrow focus.
   - **Prefer primary sources** (peer-reviewed papers, raw data, official docs, source code)
     over SEO summaries or secondary blogs.
   - **Direct filesystem handoff:** write structured outputs (CSV tables, scripts, figures)
     directly to owned paths under `data/` and return lightweight references to avoid the
     "game of telephone".
3. **CitationAgent & End-State Verification:**
   - Attach primary-source attribution (`evidence.source`, `evidence.locator`, `extracted_by`)
     to every `[[relationships]]` claim and include both `_CONTROL` and `_KNOWN_ANSWER` claims.
   - Pre-register claims in `context.toml` before judging results; never compute ad-hoc verdicts
     outside `claimcheck`.
   - Evaluate end-state checkpoints rather than rigid step counts:
     - `python -m claimcheck.validate . --check`
     - `snakemake -c1 --forcerun check_claims`
     - `python -m claimcheck.scrutiny .`
     - `python -m claimcheck.grading .`
     - the check of this workflow, at the end of `README.md`
"""


def _empty_templates() -> list[str]:
    """One block of each kind to fill in, commented out, for a project that has no data yet."""
    return [
        "# There are no data yet. Put a CSV file in data/, remove the # below, and describe your file.",
        "#",
        "# [[datasets]]",
        '# id = "observations"',
        '# origin = "computed"          # or "manual" for a file from a person, with source, retrieved and sha256',
        '# files = ["data/observations.csv"]',
        "#",
        "# [[variables]]",
        '# dataset = "observations"',
        '# name = "metric"',
        '# unit = "1"                   # such as "kJ/mol", or "1" for a number without a unit',
        '# description = "What this column means."',
        "#",
        "# [[relationships]]",
        '# id = "H1_primary_claim"',
        '# x = "observations.metric"',
        '# y = "observations.metric"',
        '# kind = "value"',
        '# method = "mean"',
        "# claimed = 0.0                # your number, written down before you look",
        '# resampling_unit = "unit_id"  # the column that says which rows belong together',
        "# [relationships.evidence]",
        '# source = "where the claim comes from, such as a paper"',
        '# locator = "context.toml#H1_primary_claim"',
        '# extracted_by = "human"',
        "",
    ]


def build_context(name: str, datasets: list[dict], *, multi_agent: bool = True) -> str:
    """The text of a new `context.toml`.

    Parameters
    ----------
    name
        The name of the project.
    datasets
        For each file its `id`, its name as `source_name`, its path in the project as `rel`, its `sha256`, its
        columns as `header`, the number of rows as `n_rows`, how many values each column has as `filled`, and the type
        of each column as `types`.
    multi_agent
        Whether to add the `[research]` block.
    """
    sources = ", ".join(d["source_name"] for d in datasets)
    L = [
        f"# Written by `python -m claimcheck.scaffold` on {datetime.date.today().isoformat()}"
        + (f" from {sources}." if datasets else "."),
    ]
    if datasets:
        L += ["# The columns and digests below were read from your data. Fill in units, meanings and claims yourself."]
    L += [
        "",
        "[project]",
        f"name = {_toml_str(name)}",
        "# One sentence about the data. It is published with them.",
        f"title = {_toml_str(name)}",
        "# Optional: license, version, date_published, citation, keywords, and `context`, what a reader has to know.",
        "",
    ]

    # A person gave these files, so their origin is `manual`. That origin has to come with a source, a date and a
    # digest, and by the digest claimcheck notices when somebody replaces a file.
    if datasets:
        L += ['# "manual" says that a person supplied the file. claimcheck stops when its sha256 is another one.']
        for d in datasets:
            L += [
                "[[datasets]]",
                f"id = {_toml_str(d['id'])}",
                'origin = "manual"',
                f"files = [{_toml_str(d['rel'])}]",
                "title = " + _toml_str(f"{d['source_name']}: {d['n_rows']} rows x {len(d['header'])} columns."),
                "source = "
                + _toml_str(
                    f"Given to `claimcheck.scaffold` as {d['source_name']}. "
                    f"Replace this with where the data actually came from."
                ),
                f"retrieved = {_toml_str(datetime.date.today().isoformat())}",
                f"sha256 = {_toml_str(d['sha256'])}",
                "",
            ]
        for d in datasets:
            L += _variables(d["id"], d["rel"], d["header"], d["n_rows"], d["filled"], d["types"])
        L += _relationship_template(datasets)
    else:
        L += _empty_templates()

    if multi_agent:
        L += build_research_toml()
    return "\n".join(L)


#: The Snakefile of every new project. The rules themselves are in the package. Two of the results need `rdflib`, and
#: are only asked for where it is installed, so that a first run does not fail without it.
SNAKEFILE = """# The rules come with claimcheck and read context.toml. `snakemake -n` lists the jobs, and
# `snakemake -c1 --forcerun check_claims` runs them.

from claimcheck.workflow import RULES as _CLAIMCHECK_RULES


rule all:
    input:
        "results/claims.json",
        "results/croissant.json",
        # results/graph.ttl and results/dcat.ttl, where the optional `rdflib` is installed
        lambda wildcards: claimcheck_triples(wildcards),
        # "results/belief.json",   # add this line when context.toml has a [belief] part


include: _CLAIMCHECK_RULES
"""

#: The README of a new project. `_readme_text` fills in the name and what there is to do.
README = """# %%NAME%%

Started by `python -m claimcheck.scaffold`.

%%TO_DO%%

## Check the claims

```bash
python -m claimcheck.validate .   # finds mistakes in context.toml
python -m claimcheck.relate .     # checks the claims, writes results/claims.json
```

If you have Snakemake, it runs every step, draws the figures and records how each file was made. It leaves out what is
there already, so tell it to check the claims again:

```bash
snakemake -c1 --forcerun check_claims
python -m claimcheck.grading .    # says which files are up to date
```

## The files

    context.toml   what the columns mean, and what is claimed about them
    data/          the tables
    Snakefile      the steps for Snakemake
    results/       what the commands write
"""

#: The part of the README about what there is to do, with data and without.
_TO_DO = """The data are %%DATA%%.

## What to fill in

Two things in `context.toml` are for you, because the data do not say them:

1. **Units.** A claim about a column without a unit comes back as `unverifiable`, which is not a pass.
2. **Claims.** There is a template with columns of your data. Remove the `#` signs and put in the number that somebody
   claims."""
_TO_DO_WITHOUT_DATA = """There are no data yet. Put a CSV file in `data/` and describe it in `context.toml`, where a
template is waiting."""


def _readme_text(name: str, data: str, *, multi_agent: bool) -> str:
    """The README of one project, with a part about AI agents if it has the files for them.

    `data` names the files and says how much is in them. It is empty if there are none.
    """
    to_do = _TO_DO.replace("%%DATA%%", data) if data else _TO_DO_WITHOUT_DATA
    text = README.replace("%%NAME%%", name).replace("%%TO_DO%%", to_do)
    if multi_agent:
        text += (
            "\n## Multi-agent research workflow\n\n"
            "Initialised with Anthropic's orchestrator-worker research schema (`[research]`):\n\n"
            "    AGENTS.md                  orchestrator-worker & citation rules for agents\n"
            "    research/plan.md           persisted plan, lab-book entry, phase summaries\n"
            "    research/subagents.jsonl   4-field delegation briefs & artifact handoffs\n\n"
            "To check it:\n\n"
            "```bash\n"
            "python -m claimcheck.bestpractices --paper multi_agent_research --root <this folder> --severity must\n"
            "```\n"
        )
    return text


def _checked_sources(directory: Path, data: Path | str | Iterable[Path | str], force: bool) -> list[Path]:
    """The given files. A `ScaffoldError` if one is missing, or if the folder cannot take a project with them."""
    sources = [Path(data)] if isinstance(data, str | Path) else [Path(d) for d in data]
    if (directory / "context.toml").exists():
        raise ScaffoldError(
            f"{directory} already holds a project, and a new context.toml would "
            f"erase its claims. Add to that file, or move it away first."
        )
    for s in sources:
        if not s.is_file():
            raise ScaffoldError(f"no data file at {s}")
        there = directory / "data" / s.name
        if there.exists() and sha256(there) != sha256(s):
            raise ScaffoldError(f"{there} exists and holds other data than {s}. Rename one.")
    names = [s.name for s in sources]
    if len(set(names)) != len(names):
        raise ScaffoldError(
            f"two of the given files share a basename ({', '.join(sorted(names))}), "
            f"so copying both into data/ would leave one of them. Rename one."
        )
    if directory.exists() and any(directory.iterdir()) and not force:
        raise ScaffoldError(
            f"{directory} is not empty (pass --force, or force=True, to write "
            f"into it anyway; every file that is there is kept)"
        )
    return sources


def _file_descriptions(sources: list[Path]) -> list[dict]:
    """What is in each file, with an id for it and the place that its copy will have in the project."""
    descriptions: list[dict] = []
    taken: set[str] = set()
    for s in sources:
        header, n_rows, filled = _read(s)
        did = _dataset_id(s, taken)
        taken.add(did)
        descriptions.append(
            {
                "id": did,
                "source_name": s.name,
                "rel": f"data/{s.name}",
                "header": header,
                "n_rows": n_rows,
                "filled": filled,
            }
        )
    return descriptions


def _copied_datasets(directory: Path, sources: list[Path], descriptions: list[dict]) -> list[dict]:
    """Copy the files into `data/`, and add the digest and the types of the columns to the description of each.

    The project reads the copies, so both are taken from the copies. The types come from the function that `croissant`
    uses for the published description, so the two agree.
    """
    (directory / "data").mkdir(parents=True, exist_ok=True)
    datasets: list[dict] = []
    for s, d in zip(sources, descriptions, strict=True):
        copy = directory / d["rel"]
        if not copy.exists():
            shutil.copy(s, copy)
        digest = sha256(copy)
        types = {c: _data_type(directory, [d["rel"]], c) for c in d["header"]}
        datasets.append({**d, "sha256": digest, "types": types})
    return datasets


def _check_context(text: str, datasets: list[dict]) -> None:
    """Raise a `ScaffoldError` if the text of the new `context.toml` is not TOML, or has other columns than the data.

    The TOML is written by hand, because Python can only read it. So it is read back here, in case a strange name has
    come out as something else. The copies in `data/` are there already at this point, and they stay.
    """
    try:
        back = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ScaffoldError(
            f"the generated context.toml does not parse ({e}). This is a bug in "
            f"claimcheck.scaffold, not in your data — please report the column "
            f"names that caused it."
        ) from e
    written = {(v["dataset"], v["name"]) for v in back.get("variables", [])}
    expected = {(d["id"], c) for d in datasets for c in d["header"]}
    if written != expected:
        raise ScaffoldError(
            f"the generated context.toml describes different columns from the "
            f"data: {sorted(expected ^ written)}. This is a bug in "
            f"claimcheck.scaffold."
        )


def _write_project(
    directory: Path | str, data: Path | str | Iterable[Path | str], name: str | None, force: bool, multi_agent: bool
) -> dict:
    """The work of `scaffold` and `init_project`. No file that is there is replaced, also not with `force`."""
    # Look at the folder and at all the files first, so that a refusal leaves no half of a project behind.
    directory = Path(directory)
    sources = _checked_sources(directory, data, force)
    name = name or _slug(directory.resolve().name)
    descriptions = _file_descriptions(sources)

    # Everything is accepted, so write. The copies come first, because `context.toml` holds their digests.
    datasets = _copied_datasets(directory, sources, descriptions)
    text = build_context(name, datasets, multi_agent=multi_agent)
    _check_context(text, datasets)

    # The files to write, by their path in the project.
    n_num = sum(1 for d in datasets for c in d["header"] if d["types"][c] in _NUMERIC)
    n_rows = sum(d["n_rows"] for d in datasets)
    n_cols = sum(len(d["header"]) for d in datasets)
    sources_label = ", ".join(d["source_name"] for d in datasets)
    about = f"{sources_label}: {n_rows} row(s), {n_cols} column(s), {n_num} numeric" if datasets else ""
    files = {
        "context.toml": text,
        "Snakefile": SNAKEFILE,
        "README.md": _readme_text(name, about, multi_agent=multi_agent),
    }
    research_files = (
        {
            "AGENTS.md": AGENTS_MD,
            "research/plan.md": build_research_plan(name, datasets),
            "research/subagents.jsonl": "",
        }
        if multi_agent
        else {}
    )
    files |= research_files
    # Write only what is not there yet.
    kept = [rel for rel in files if (directory / rel).exists()]
    for rel in files:
        if rel not in kept:
            atomic_write_text(directory / rel, files[rel])

    return {
        "name": name,
        "directory": str(directory),
        "kept": kept,
        "datasets": [
            {
                "id": d["id"],
                "file": d["rel"],
                "rows": d["n_rows"],
                "columns": len(d["header"]),
                "sha256": d["sha256"],
                "types": d["types"],
            }
            for d in datasets
        ],
        "rows": n_rows,
        "columns": n_cols,
        "numeric_columns": n_num,
        "undeclared_units": [f"{d['id']}.{c}" for d in datasets for c in d["header"] if d["types"][c] in _NUMERIC],
        "relationships": 0,
        "multi_agent": multi_agent,
        "research_files": list(research_files),
    }


def scaffold(
    directory: Path | str,
    data: Path | str | Iterable[Path | str],
    *,
    name: str | None = None,
    force: bool = False,
    multi_agent: bool = True,
) -> dict:
    """Write a new project around one or more CSV files.

    Parameters
    ----------
    directory
        The folder for the project. It does not have to exist yet.
    data
        The path of a CSV file, or a list of them. The project gets copies.
    name
        The name of the project. By default it is made from the name of the folder.
    force
        Whether to write into a folder that has other files in it. Every file that is there is kept.
    multi_agent
        Whether to add the files for several AI agents that share the work.

    Returns
    -------
    dict
        What is in the project: the files with their rows and columns, the columns that still need a unit, and the
        files that were there before and are kept.

    Raises
    ------
    ScaffoldError
        If the folder already holds a project, if it is not empty and `force` is not set, or if a file is missing or
        cannot be used. Nothing is written then. Only a `context.toml` that comes out wrong is noticed later, when the
        copies in `data/` are there already.
    """
    if not data:
        raise ScaffoldError("no data file given; a project needs at least one")
    return _write_project(directory, data, name, force, multi_agent)


def init_project(
    directory: Path | str,
    data: Path | str | Iterable[Path | str] | None = None,
    *,
    name: str | None = None,
    force: bool = False,
) -> dict:
    """Start a project for several AI agents, with or without data. The rest is as for `scaffold`."""
    return _write_project(directory, data or [], name, force, multi_agent=True)


@command
def main(argv: list[str] | None = None) -> int:
    """Start a project, and say what was found in the data and what is still missing."""
    ap = argparse.ArgumentParser(
        prog="python -m claimcheck.scaffold", description="Start a project from one or more CSV files."
    )
    ap.add_argument("directory", help="the folder for the new project")
    ap.add_argument(
        "data", nargs="*", metavar="data.csv", help="a table to copy into it; only --init works without one"
    )
    ap.add_argument("--init", action="store_true", help="start a project for several AI agents, with or without data")
    ap.add_argument("--name", help="the name of the project (default: made from the name of the folder)")
    ap.add_argument("--force", action="store_true", help="write into a folder that is not empty; files there are kept")
    ap.add_argument(
        "--no-multi-agent", action="store_true", help="leave out the files for AI agents (not with --init)"
    )
    # Options may stand between the files too.
    a = ap.parse_intermixed_args(argv)
    if a.init:
        d = init_project(a.directory, a.data, name=a.name, force=a.force)
    else:
        d = scaffold(a.directory, a.data, name=a.name, force=a.force, multi_agent=not a.no_multi_agent)

    print(f"  {d['directory']}  —  {len(d['datasets'])} dataset(s), {d['rows']} row(s), {d['columns']} column(s)")
    for ds in d["datasets"]:
        print(f"    {ds['file']:<32} {ds['rows']:>6} rows  sha256:{ds['sha256'][:12]}…")
    if d["undeclared_units"]:
        print(
            f"  {len(d['undeclared_units'])} numeric column(s) with NO "
            f"declared unit: {', '.join(d['undeclared_units'][:6])}"
            f"{' …' if len(d['undeclared_units']) > 6 else ''}"
        )
        print("  -> every relationship touching one returns `unverifiable` until you declare it.")
    if d["multi_agent"]:
        print(f"  multi-agent research files: {', '.join(d['research_files'])}")
    if d["kept"]:
        print(f"  kept as they were: {', '.join(d['kept'])}")
    if "Snakefile" in d["kept"]:
        print(
            "  -> to check claims in your own workflow, add to your Snakefile:\n"
            "     from claimcheck.workflow import RULES\n     include: RULES"
        )
    print(
        "  0 relationships: the template in context.toml is commented out, "
        "because\n     `claimed` is a number only you can supply."
    )
    to_do = "fill in units and a claim in" if d["datasets"] else "put a CSV file in data/ and describe it in"
    print(f"\n  Next: {to_do} context.toml, then run")
    folder = shlex.quote(str(d["directory"]))
    print(f"    python -m claimcheck.validate {folder}\n    python -m claimcheck.relate {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
