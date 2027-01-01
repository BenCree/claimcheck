"""Let an AI assistant work with claimcheck.

MCP, the Model Context Protocol (https://modelcontextprotocol.io), is an open standard by which a program can offer
tools to an AI assistant: the assistant reads the list, asks for one of them, and gets the answer back as text. This
module is such a program, an MCP server. With its tools an assistant can read the verdicts and the open questions of a
project, add claims or take them out, run the checks, and start a new project. `docs/propose_and_mcp.md` says what
each tool does.

The program that the assistant runs in, the client, starts the server and talks to it over standard input and output.
Every message is one line of JSON, in the form of JSON-RPC 2.0 (https://www.jsonrpc.org/specification).

    python -m claimcheck.mcp_server my_project              # answer messages until the input ends
    python -m claimcheck.mcp_server my_project --connect    # register the server in Claude Code
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tomllib
from datetime import date, datetime, time
from pathlib import Path
from types import ModuleType
from typing import Any, TextIO

from claimcheck import __version__, dashboard, grading, propose, scaffold, scrutiny, validate, workflow
from claimcheck._io import atomic_write_text, only_writer
from claimcheck.bestpractices import BEST_PRACTICE
from claimcheck.datasets import LEVELS
from claimcheck.relate import ESTIMATORS, read_verdicts
from claimcheck.scaffold import _toml_str

__all__ = [
    "PROTOCOL_VERSION",
    "SERVER_INFO",
    "TOOLS",
    "call_tool",
    "connect_claude_mcp",
    "handle_message",
    "serve",
]

#: The version of MCP that the server answers with when a client does not say which one it speaks.
PROTOCOL_VERSION = "2024-11-05"
#: How the server introduces itself to a client.
SERVER_INFO = {"name": "claimcheck", "version": __version__}
#: A key that TOML allows without quotes.
_BARE_KEY_RE = re.compile(r"[A-Za-z0-9_-]+")
#: The sections of `context.toml` that `claimcheck_register_claim` can change.
_ALLOWED_PATCH_SECTIONS = frozenset(
    {
        "project",
        "datasets",
        "variables",
        "relationships",
        "belief",
        "jobs",
        "units",
        "research",
    }
)

#: The description of `claimcheck_register_claim`. It names the keys that every entry needs, because the assistant
#: reads it before it writes one.
_REGISTER_CLAIM_DESC = (
    "Upsert [[datasets]], [[variables]], and/or [[relationships]] blocks into context.toml "
    "after full schema and header validation (rejects broken declarations before writing). "
    "Required keys — [[datasets]]: `id`, `origin` ('computed' or 'manual'), "
    "`files` (['data/...csv']); [[variables]]: `dataset` (dataset id), `name` (CSV column), "
    "`unit` (e.g. 'number' or '1'); [[relationships]]: unique `id`, `x` ('dataset.column'), "
    "`y` ('dataset.column'), `kind` ('value' or 'correlation'), `method`, `claimed` (number) "
    "or `claimed_range` ([lo, hi] using bare -inf/inf), and `resampling_unit` (bare column, "
    "e.g. 'session'). Re-declaring an existing dataset id, variable (dataset, name), or "
    "relationship id replaces the old block in place. Leave a claim whose result has been seen as it "
    "is and register a better one under a new id: an edit is reported as `changed_claim`."
)

#: Every tool takes this argument: another project folder than the one that the server was started with.
_ROOT_PROP = {"type": "string", "description": "Optional experiment directory override."}

#: What a client is told about each tool: its name, what it does, and its arguments as a JSON Schema
#: (https://json-schema.org). `call_tool` does the work.
TOOLS: list[dict[str, Any]] = [
    {
        "name": "claimcheck_get_schema",
        "description": (
            "Return the complete context.toml schema rules, valid method -> kind mappings, "
            "method-specific required keys, and copy-paste TOML examples (mean, binomial_count, "
            "mean_diff, pool_check, pearson known answer, control)."
        ),
        "inputSchema": {"type": "object", "properties": {"root": _ROOT_PROP}},
    },
    {
        "name": "claimcheck_get_context",
        "description": (
            "Read current context.toml text together with structured lists of declared "
            "datasets, variables, and relationships."
        ),
        "inputSchema": {"type": "object", "properties": {"root": _ROOT_PROP}},
    },
    {
        "name": "claimcheck_list_questions",
        "description": (
            "List open questions (refutations, unverifiable claims, spec errors, missing "
            "controls, missing known answers, open belief assumptions) and recorded answers."
        ),
        "inputSchema": {"type": "object", "properties": {"root": _ROOT_PROP}},
    },
    {
        "name": "claimcheck_propose_experiment",
        "description": (
            "Write a proposed follow-up experiment and candidate context.toml claim block "
            "beside a question ID in results/proposals.json and rebuild results/dashboard.html."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["question_id", "proposed_experiment"],
            "properties": {
                "root": _ROOT_PROP,
                "question_id": {
                    "type": "string",
                    "description": "Question ID from claimcheck_list_questions.",
                },
                "proposed_experiment": {
                    "type": "string",
                    "description": "Concise experiment proposal.",
                },
                "next_claim_toml": {
                    "type": "string",
                    "description": "Optional candidate [[relationships]] TOML.",
                },
                "expected_cost": {
                    "type": "string",
                    "description": "Optional runtime/compute cost estimate.",
                },
                "answered_by": {
                    "type": "string",
                    "description": "Model or operator name (default: mcp-operator).",
                },
            },
        },
    },
    {
        "name": "claimcheck_get_verdicts",
        "description": "Read the adjudicated verdicts from results/claims.json.",
        "inputSchema": {"type": "object", "properties": {"root": _ROOT_PROP}},
    },
    {
        "name": "claimcheck_validate",
        "description": (
            "Validate context.toml schema, method rules, and column/resampling_unit references "
            "against dataset headers on disk."
        ),
        "inputSchema": {"type": "object", "properties": {"root": _ROOT_PROP}},
    },
    {
        "name": "claimcheck_grade",
        "description": "Check provenance grades and whether results/graph.ttl is present.",
        "inputSchema": {"type": "object", "properties": {"root": _ROOT_PROP}},
    },
    {
        "name": "claimcheck_build_dashboard",
        "description": "Rebuild the self-contained HTML dashboard (one figure per claim + open Q&A).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "root": _ROOT_PROP,
                "open_browser": {
                    "type": "boolean",
                    "description": "Open in browser when a display is available.",
                },
            },
        },
    },
    {
        "name": "claimcheck_roll_dice",
        "description": (
            "Only for the dice tutorial (needs dice_lab.py): roll 1 to 3 dice at once with "
            "dice_lab.roll_dice(), write a CSV under data/, and return the written row count "
            "and exact CSV column names."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["die_ids", "out_csv"],
            "properties": {
                "root": _ROOT_PROP,
                "die_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "1 to 3 distinct die IDs (e.g. ['die_01', 'die_02', 'die_03']).",
                },
                "n_sessions": {
                    "type": "integer",
                    "description": "Number of independent sessions. Without it dice_lab.py decides (tutorial: 10).",
                },
                "rolls_per_session": {
                    "type": "integer",
                    "default": 10,
                    "description": "Rolls per die per session.",
                },
                "surface": {
                    "type": "string",
                    "default": "felt",
                    "description": "Rolling surface ('felt', 'glass' or 'both').",
                },
                "seed": {
                    "type": "integer",
                    "default": 20261202,
                    "description": "Random seed. The same one gives the same rolls again, not new data.",
                },
                "out_csv": {
                    "type": "string",
                    "description": "Relative output CSV path under experiment dir ('data/b1.csv').",
                },
                "per_die_dir": {
                    "type": "string",
                    "description": "Optional relative directory for per-die split CSVs.",
                },
            },
        },
    },
    {
        "name": "claimcheck_get_dice_statistics",
        "description": (
            "Only for the dice tutorial (needs dice_lab.py): call dice_lab.get_dice_statistics() "
            "on a roll CSV for descriptive counts and means (not verdicts)."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["csv_path"],
            "properties": {
                "root": _ROOT_PROP,
                "csv_path": {
                    "type": "string",
                    "description": "Relative path to a roll CSV (e.g. 'data/batch1.csv').",
                },
            },
        },
    },
    {
        "name": "claimcheck_register_claim",
        "description": _REGISTER_CLAIM_DESC,
        "inputSchema": {
            "type": "object",
            "required": ["toml_block"],
            "properties": {
                "root": _ROOT_PROP,
                "toml_block": {
                    "type": "string",
                    "description": ("Valid TOML declaring [[datasets]], [[variables]], [[relationships]]."),
                },
                "allow_missing_units": {
                    "type": "boolean",
                    "default": False,
                    "description": "Allow registering claims before declaring [[variables]] units.",
                },
            },
        },
    },
    {
        "name": "claimcheck_remove_claim",
        "description": (
            "Remove an outdated or mistaken relationship (`claim_id`), dataset (`dataset_id`), "
            "or variable (`variable` as 'dataset.name') from context.toml, or clear a recorded "
            "question answer (`question_id`), writing atomically."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "root": _ROOT_PROP,
                "claim_id": {"type": "string", "description": "Relationship id to remove."},
                "dataset_id": {"type": "string", "description": "Dataset id to remove."},
                "variable": {
                    "type": "string",
                    "description": "Variable to remove, formatted as 'dataset.name'.",
                },
                "question_id": {
                    "type": "string",
                    "description": "Question ID whose recorded answer should be cleared.",
                },
            },
        },
    },
    {
        "name": "claimcheck_run_snakemake",
        "description": (
            "Run the claimcheck adjudication pipeline (Snakemake `-n` then `-c1` when installed, "
            "or pure-Python fallback) to validate context.toml, adjudicate claims, render "
            "figures, emit metadata/ontology files, and rebuild results/dashboard.html. Returns each "
            "claim's verdict with its reason, and warnings: report a warning together with the "
            "verdict of the claim it names. A BEST_PRACTICE warning names a check and no claim. It is about the "
            "files of a simulation."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "root": _ROOT_PROP,
                "target": {
                    "type": "string",
                    "default": "all",
                    "description": "Pipeline target (default: all).",
                },
            },
        },
    },
    {
        "name": "claimcheck_init_project",
        "description": (
            "Initialise a new multi-agent claimcheck project (with or without initial CSVs), "
            "writing context.toml (with [research]), Snakefile, README.md, AGENTS.md, "
            "research/plan.md, and research/subagents.jsonl."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "root": _ROOT_PROP,
                "directory": {
                    "type": "string",
                    "description": "Target directory to initialise (defaults to server root).",
                },
                "name": {"type": "string", "description": "Optional project name."},
                "csv_files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of CSV files to copy into data/.",
                },
                "force": {
                    "type": "boolean",
                    "default": False,
                    "description": (
                        "Allow a non-empty directory. Files that are there are kept; a directory with a "
                        "context.toml is refused."
                    ),
                },
            },
        },
    },
    {
        "name": "claimcheck_log_subagent",
        "description": (
            "Validate a 4-field subagent delegation brief (objective, output_format, "
            "tools_and_sources, task_boundaries) and disjoint parallel-wave owned_paths, "
            "then atomically upsert by id into research/subagents.jsonl."
        ),
        "inputSchema": {
            "type": "object",
            "required": [
                "id",
                "objective",
                "output_format",
                "tools_and_sources",
                "task_boundaries",
            ],
            "properties": {
                "root": _ROOT_PROP,
                "id": {"type": "string", "description": "Unique subagent identifier."},
                "objective": {
                    "type": "string",
                    "description": "Specific research objective (>= 15 characters).",
                },
                "output_format": {
                    "type": "string",
                    "description": "Expected artifact format and schema.",
                },
                "tools_and_sources": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Allowed tools and preferred primary sources.",
                },
                "task_boundaries": {
                    "type": "object",
                    "required": ["owned_paths", "max_tool_calls"],
                    "properties": {
                        "owned_paths": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "excluded_paths": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "max_tool_calls": {"type": "integer"},
                    },
                },
                "wave": {"type": "integer", "default": 1},
                "effort_tier": {
                    "type": "string",
                    "enum": ["simple", "comparison", "complex"],
                    "default": "comparison",
                },
                "search_strategy": {"type": "string", "default": "broad_to_narrow"},
                "artifact_paths": {"type": "array", "items": {"type": "string"}},
                "tool_calls": {"type": "integer", "default": 0},
                "read_only": {"type": "boolean", "default": False},
                "status": {
                    "type": "string",
                    "enum": ["planned", "running", "completed", "failed"],
                    "default": "planned",
                },
            },
        },
    },
]


# Python can read TOML but not write it, and claimcheck itself uses nothing outside the standard library. So the next
# functions write it.


def _toml_key(k: str) -> str:
    """The key, in quotes if it holds anything but the letters a to z, digits, `_` and `-`."""
    return k if _BARE_KEY_RE.fullmatch(k) else _toml_str(k)


def _dotted_path(parts: list[str]) -> str:
    """The full name of a table inside other tables, such as `research.roles.subagent`."""
    return ".".join(_toml_key(p) for p in parts)


def _is_table_array(v: Any) -> bool:
    """Whether a value is written as `[[name]]` entries: a list that holds at least one table and nothing else."""
    return isinstance(v, list) and len(v) > 0 and all(isinstance(x, dict) for x in v)


def _toml_value(v: Any) -> str:
    """One value on one line, as TOML writes it. Raises `TypeError` for what TOML cannot hold, such as None."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return repr(v)
    if isinstance(v, str):
        return _toml_str(v)
    if isinstance(v, (datetime, date, time)):
        return v.isoformat()
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        inner = ", ".join(f"{_toml_key(str(k))} = {_toml_value(val)}" for k, val in v.items())
        return "{ " + inner + " }"
    raise TypeError(f"unsupported TOML value {v!r} ({type(v).__name__})")


def _emit_table(prefix: list[str], tbl: dict[str, Any], out: list[str], header: bool) -> None:
    """Append the lines of one table to `out`: its own values first, then the tables inside it.

    In TOML a value belongs to the last header above it, so a value that came later would end up in an inner table.
    """
    scalars = [(k, v) for k, v in tbl.items() if not isinstance(v, dict) and not _is_table_array(v)]
    subtables = [(k, v) for k, v in tbl.items() if isinstance(v, dict)]
    arr_tables = [(k, v) for k, v in tbl.items() if _is_table_array(v)]

    # A table that holds only other tables needs no header, because theirs name it too. An empty one does, or it
    # would be lost.
    only_tables = not scalars and (subtables or arr_tables)
    if header and not only_tables:
        out.append(f"[{_dotted_path(prefix)}]")
    for k, v in scalars:
        out.append(f"{_toml_key(k)} = {_toml_value(v)}")
    if header and not only_tables:
        out.append("")

    for k, sub in subtables:
        _emit_table([*prefix, k], sub, out, header=True)
    for k, arr in arr_tables:
        for item in arr:
            out.append(f"[[{_dotted_path([*prefix, k])}]]")
            _emit_table([*prefix, k], item, out, header=False)
            if out and out[-1] != "":
                out.append("")


def _dump_toml(doc: dict[str, Any]) -> str:
    """A whole document as TOML, its sections in the usual order. There are no comments in it."""
    preferred = ("project", "datasets", "variables", "relationships", "belief", "jobs", "research")
    ordered_keys = [k for k in preferred if k in doc] + [k for k in doc if k not in preferred]
    ordered_doc = {k: doc[k] for k in ordered_keys}

    out: list[str] = []
    # Values that are in no table have to stand above the first header. An empty list is one of them, because it has no
    # entry that could be written as `[[name]]`.
    top_scalars = [(k, v) for k, v in ordered_doc.items() if not isinstance(v, dict) and not _is_table_array(v)]
    for k, v in top_scalars:
        out.append(f"{_toml_key(k)} = {_toml_value(v)}")
    if top_scalars:
        out.append("")

    for k, v in ordered_doc.items():
        if isinstance(v, dict):
            _emit_table([k], v, out, header=True)
        elif _is_table_array(v):
            for item in v:
                out.append(f"[[{_toml_key(k)}]]")
                _emit_table([k], item, out, header=False)
                if out and out[-1] != "":
                    out.append("")

    # Read it back, so that a mistake made here ends in an error and not in somebody's file.
    text = "\n".join(out).strip() + "\n"
    tomllib.loads(text)
    return text


def _toml_pieces(text: str) -> list[list[str]]:
    """The text cut at its headers: one piece for each `[[entry]]` or `[table]`, as [section, lines, what follows].

    What follows are the blank lines, together with the comments below those, because they are about the next entry.
    `[table.part]` stays in the piece of `[table]`. The first piece has no section and holds what is above all headers.
    """
    pieces = [["", "", ""]]
    for line in (text.rstrip("\n") + "\n").splitlines(keepends=True):
        section, lines, after = pieces[-1]
        header = re.match(r"\[\[?\s*([\w-]+)\s*([.\]])", line)
        if header and (header[1] != section or header[2] == "]"):
            pieces.append([header[1], line, ""])
        elif not line.strip() or (after and line.lstrip().startswith("#")):
            pieces[-1] = [section, lines, after + line]
        else:
            pieces[-1] = [section, lines + after + line, ""]
    return pieces


def _edit_toml(text: str, new: dict[str, Any]) -> str:
    """`text` changed so that it says what `new` says, with the comments of everything that stays the same.

    People write comments in `context.toml`, and `scaffold` fills a new one with advice. So only the entries that
    change are written anew. Those lose the comments inside them.
    """

    # Each section as a list of its entries. A plain table is a list of one, and an empty list counts as no section.
    def rows(doc: dict[str, Any]) -> dict[str, list[Any]]:
        return {k: list(v) if _is_table_array(v) else [v] for k, v in doc.items() if v != []}

    # Some entries of one section as new lines.
    def dump(name: str, entries: list[Any]) -> str:
        return _dump_toml({name: entries if _is_table_array(new[name]) else entries[0]})

    # Go through the old entries and the new ones side by side. An entry that is the same keeps its lines. If no new
    # one is left, or the next one has another name, the old entry was removed and its lines go. Otherwise it has
    # changed and is written anew.
    pieces = _toml_pieces(text)
    said, todo = rows(tomllib.loads(text)), rows(new)
    last: dict[str, list[str]] = {}
    for piece in pieces:
        name = piece[0]
        if not said.get(name):
            continue
        last[name] = piece
        was = said[name].pop(0)
        now = todo.get(name) or [None]
        if now[0] == was:
            now.pop(0)
        elif now[0] is None or (_is_table_array(new[name]) and _entry_name(name, now[0]) != _entry_name(name, was)):
            piece[1] = ""
        else:
            piece[1] = dump(name, [now.pop(0)])

    # What is left over is new. It goes behind the last entry of its section, or to the end of the file.
    for name, added in todo.items():
        if added == said.get(name, []):
            continue
        if name in last:
            last[name][1] += "\n" + dump(name, added)
        else:
            pieces[-1][2] += "\n" + dump(name, added)

    # The text was cut line by line, so a line inside a long string that looks like a header can mislead all of this.
    # Read the result back, and if it does not say `new`, write the whole file anew and give up the comments.
    edited = "".join(piece[1] + piece[2] for piece in pieces)
    try:
        return edited if rows(tomllib.loads(edited)) == rows(new) else _dump_toml(new)
    except tomllib.TOMLDecodeError:
        return _dump_toml(new)


def _entry_name(section: str, entry: Any) -> str | None:
    """What an entry is called: a variable by dataset and column, a belief by its three parts, the rest by `id`.

    None if any of that is missing, blank or not text.
    """
    keys = {"variables": ("dataset", "name"), "claims": ("subject", "predicate", "object")}.get(section, ("id",))
    parts = [entry.get(k) for k in keys] if isinstance(entry, dict) else []
    named = [p for p in parts if isinstance(p, str) and p.strip()]
    return ".".join(named) if len(named) == len(keys) else None


def _load_dice_lab(root: Path) -> ModuleType:
    """The `dice_lab.py` of a project, loaded as a module. Loading it runs the code in it."""
    lab_path = root / "dice_lab.py"
    if not lab_path.is_file():
        raise FileNotFoundError(f"no dice_lab.py in {root}")
    spec = importlib.util.spec_from_file_location("claimcheck_dice_lab", lab_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {lab_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _dice_facts(root: Path) -> dict[str, Any]:
    """What an assistant has to know to roll dice: the main columns of a roll, and which dice and surfaces there are.

    The dice are the experiment of tutorial T001, and two of the tools are there for it. This is for a project with a
    `dice_lab.py`.
    """
    dice_info: dict[str, Any] = {
        "default_columns": [
            "die_id",
            "surface",
            "session",
            "roll_id",
            "face",
            "face_copy",
            "is_six",
        ],
        "max_dice_per_call": 3,
        "surfaces": ["felt", "glass"],
    }
    # The file can have other dice than the tutorial, so ask it. If it cannot be loaded, the rules are still worth
    # sending.
    try:
        mod = _load_dice_lab(root)
        dice_info["dice_ids"] = list(getattr(mod, "DICE_IDS", ()))
        dice_info["surfaces"] = list(getattr(mod, "SURFACES", ("felt", "glass")))
        dice_info["supports_per_die_dir"] = "per_die_dir" in inspect.signature(mod.roll_dice).parameters
    except Exception:
        pass
    return dice_info


def _schema_doc(root: Path) -> dict[str, Any]:
    """The rules of `context.toml` as one table, with examples to copy: the reply of `claimcheck_get_schema`."""
    # Each method, with the kind of claim that it can check: `value` or `correlation`.
    methods = {m: ESTIMATORS[m][1] for m in sorted(ESTIMATORS)}
    return {
        "sections": {
            "project": {"required": ["name"], "optional": ["title", "context", "license"]},
            "datasets": {
                "required": ["id", "origin", "files"],
                "origins": ["computed", "manual"],
                "levels": list(LEVELS),
                "manual_required": ["source", "retrieved", "sha256"],
            },
            "variables": {
                "required": ["dataset", "name", "unit"],
                "note": (
                    "Every column named in `x`, `y`, or `baseline` MUST have a [[variables]] "
                    "entry with a non-empty `unit` (e.g. 'kcal/mol', or '1' for 0/1 flags)."
                ),
            },
            "relationships": {
                "required": ["id", "x", "y", "kind", "method", "claimed_or_claimed_range"],
                "recommended": ["resampling_unit", "evidence.source"],
                "range_rule": (
                    "Use `claimed_range = [lo, hi]` with bare TOML `-inf` or `inf` for open "
                    "bounds (NEVER string '\"inf\"')."
                ),
            },
        },
        "methods": methods,
        "method_rules": {
            "mean": "kind='value', x=y ('dataset.column'), resampling_unit='session'",
            "fraction": "kind='value', x=y (a 0/1 column), bootstrap CI over resampling_unit",
            "binomial_count": (
                "kind='value', x=y, exact Clopper-Pearson CI on ONE 0/1 row per resampling_unit; "
                "optional p_null strictly in (0, 1)"
            ),
            "mean_diff": (
                "kind='value', x='dataset.group_01' (must be 0/1), y='dataset.column', claimed=0.0, "
                "resampling_unit='session'"
            ),
            "pool_check": (
                "kind='value', x=y, group='session', resampling_unit='session', "
                "protocol='condition', claimed=1 (no claimed_range)"
            ),
            "pooled_sd": (
                "kind='value', x=y, group='session', resampling_unit='session', "
                "optional interval in ['chi2', 'bootstrap']"
            ),
            "pearson": "kind='correlation', x='dataset.col_a', y='dataset.col_b'",
            "spearman": "kind='correlation', rank correlation, optional tie_tol > 0",
            "roc_auc_difference": "kind='correlation', x=label, y=score, baseline='dataset.base'",
            "bedroc": "kind='correlation', alpha > 0 required",
            "stratified_dF": "kind='value', x and y in different datasets, kT > 0 required",
        },
        **({"dice_lab": _dice_facts(root)} if (root / "dice_lab.py").is_file() else {}),
        "examples": {
            "mean": (
                '[[datasets]]\nid = "errors"\norigin = "computed"\nfiles = ["data/errors.csv"]\n\n'
                '[[variables]]\ndataset = "errors"\nname = "error"\nunit = "kcal/mol"\n\n'
                '[[relationships]]\nid = "M1_no_offset"\nx = "errors.error"\ny = "errors.error"\n'
                'kind = "value"\nmethod = "mean"\nclaimed = 0.0\nresampling_unit = "batch"\n'
                'evidence.source = "The method reads neither too high nor too low."\n'
            ),
            "binomial_count": (
                '[[datasets]]\nid = "runs"\norigin = "computed"\nfiles = ["data/runs.csv"]\n\n'
                '[[variables]]\ndataset = "runs"\nname = "converged"\nunit = "1"\n\n'
                '[[relationships]]\nid = "BC1_most_runs_converge"\nx = "runs.converged"\ny = "runs.converged"\n'
                'kind = "value"\nmethod = "binomial_count"\nclaimed_range = [0.5, 1.0]\nresampling_unit = "run"\n'
            ),
            "mean_diff": (
                '[[variables]]\ndataset = "errors"\nname = "is_charged"\nunit = "1"\n\n'
                '[[relationships]]\nid = "D1_charged_minus_neutral"\nx = "errors.is_charged"\ny = "errors.error"\n'
                'kind = "value"\nmethod = "mean_diff"\nclaimed = 0.0\nresampling_unit = "batch"\n'
            ),
            "pool_check": (
                '[[relationships]]\nid = "P1_batches_may_be_pooled"\nx = "errors.error"\ny = "errors.error"\n'
                'kind = "value"\nmethod = "pool_check"\ngroup = "batch"\nprotocol = "solvent"\nclaimed = 1\n'
                'resampling_unit = "batch"\n'
            ),
            "pearson_known_answer": (
                '[[variables]]\ndataset = "errors"\nname = "error_copy"\nunit = "kcal/mol"\n\n'
                '[[relationships]]\nid = "KA1_copy_KNOWN_ANSWER"\nx = "errors.error"\ny = "errors.error_copy"\n'
                'kind = "correlation"\nmethod = "pearson"\nclaimed = 1.0\nresampling_unit = "batch"\n'
                'evidence.source = "Known answer: exact copy equals 1.0."\n'
            ),
            "control": (
                '[[variables]]\ndataset = "errors"\nname = "random"\nunit = "1"\n\n'
                '[[relationships]]\nid = "CTL1_random_CONTROL"\nx = "errors.random"\ny = "errors.error"\n'
                'kind = "correlation"\nmethod = "spearman"\nclaimed = 0.0\nresampling_unit = "batch"\n'
                'evidence.source = "Control: random numbers have nothing to do with the error."\n'
            ),
        },
        "research_workflow": {
            "schema": scaffold.RESEARCH_SCHEMA_VERSION,
            "source": scaffold.RESEARCH_SOURCE_URL,
            "pattern": "orchestrator-worker",
            "files": ["AGENTS.md", "research/plan.md", "research/subagents.jsonl"],
            "required_brief_fields": list(scaffold.REQUIRED_BRIEF_FIELDS),
            "effort_scaling": {
                "simple": {"max_agents": 1, "min_tool_calls": 3, "max_tool_calls": 10},
                "comparison": {
                    "min_subagents": 2,
                    "max_subagents": 4,
                    "min_tool_calls_per_subagent": 10,
                    "max_tool_calls_per_subagent": 15,
                },
                "complex": {
                    "min_subagents": 5,
                    "max_subagents": 15,
                    "wave_size": 5,
                    "min_tool_calls_per_subagent": 10,
                    "max_tool_calls_per_subagent": 25,
                },
            },
            "subagent_record_example": {
                "id": "sub_a_primary_data",
                "wave": 1,
                "effort_tier": "comparison",
                "objective": "Gather and verify primary experimental table for arm A.",
                "output_format": "CSV table with declared column names and units.",
                "tools_and_sources": ["claimcheck_get_schema", "primary_source"],
                "task_boundaries": {
                    "owned_paths": ["data/arm_a.csv"],
                    "excluded_paths": ["data/arm_b.csv"],
                    "max_tool_calls": 12,
                },
                "search_strategy": "broad_to_narrow",
                "artifact_paths": ["data/arm_a.csv"],
                "tool_calls": 4,
                "read_only": False,
                "status": "completed",
            },
            "context_toml_template": "\n".join(scaffold.build_research_toml()),
        },
    }


def _resolve_root(default_root: Path, args: dict[str, Any]) -> Path:
    """The project folder that a call is about: its argument `root`, or else the one the server was started with."""
    return Path(args["root"]).resolve() if args.get("root") else default_root.resolve()


def _upsert(section: str, entries: list[Any], new: list[Any]) -> tuple[list[str], list[str]]:
    """Put each new entry in the place of the one with its name, or at the end of `entries`.

    Returns the names that were added and the names that were updated.
    """
    added: list[str] = []
    updated: list[str] = []
    for entry in new:
        name = _entry_name(section, entry)
        at = next((i for i, e in enumerate(entries) if name and _entry_name(section, e) == name), None)
        if at is None:
            entries.append(entry)
        else:
            entries[at] = entry
        if name:
            (added if at is None else updated).append(name)
    return added, updated


def _upsert_context(
    base_doc: dict[str, Any], patch_doc: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, list[str]], dict[str, list[str]], set[str]]:
    """A copy of `base_doc` with everything from `patch_doc` in it.

    Also returns the names added and updated, by section, and the ids of the claims in `patch_doc`.
    """
    # A key outside the known sections is refused. Most likely the header above an entry was forgotten.
    unexpected = set(patch_doc) - _ALLOWED_PATCH_SECTIONS
    if unexpected:
        bad = ", ".join(sorted(unexpected))
        raise ValueError(
            f"toml_block has top-level keys ({bad}) outside [[datasets]], [[variables]], "
            "or [[relationships]]; wrap entries in the appropriate [[...]] table header"
        )
    # Sections with many entries: a new entry replaces the one with its name as a whole.
    merged = copy.deepcopy(base_doc)
    added: dict[str, list[str]] = {}
    updated: dict[str, list[str]] = {}
    for section in ("datasets", "variables", "relationships"):
        new = patch_doc.get(section, [])
        if not isinstance(new, list):
            raise ValueError(f"`{section}` in toml_block must use [[{section}]] array-of-tables")
        added[section], updated[section] = _upsert(section, merged.setdefault(section, []), new)
    # `validate` calls a claim without an id `<no id>` too, so its complaints can be matched with these.
    touched_claims = {_entry_name("relationships", r) or "<no id>" for r in patch_doc.get("relationships", [])}

    # Plain tables: a new key replaces the one with its name, and the other keys stay. Inside `[belief]` the nodes, the
    # claims and `rests_on` are merged entry by entry too.
    for section in sorted(_ALLOWED_PATCH_SECTIONS - set(added)):
        new = patch_doc.get(section)
        if new is None:
            continue
        if not isinstance(new, dict):
            raise ValueError(f"[{section}] in toml_block must be a table")
        table = merged.setdefault(section, {})
        for key, value in new.items():
            if section == "belief" and key in ("nodes", "claims"):
                _upsert(key, table.setdefault(key, []), value)
            elif section == "belief" and key == "rests_on":
                table.setdefault(key, {}).update(value)
            else:
                table[key] = value
    return merged, added, updated, touched_claims


def _register_claim(root: Path, args: dict[str, Any]) -> dict[str, Any]:
    """Add the entries in `toml_block` to `context.toml`, or replace the ones with their names, if the result is valid.

    The file is written at the very end, so a refusal leaves it as it was.
    """
    block = str(args.get("toml_block", "")).strip()
    if not block:
        raise ValueError("toml_block is empty")
    try:
        patch_doc = tomllib.loads(block)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"invalid TOML syntax in toml_block: {exc}") from exc

    # A project without a `context.toml` starts with nothing but its name, which is the name of the folder.
    ctx = root / "context.toml"
    text = ctx.read_text(encoding="utf-8") if ctx.is_file() else ""
    if text:
        base_doc = tomllib.loads(text)
    else:
        base_doc = {
            "project": {"name": root.name},
            "datasets": [],
            "variables": [],
            "relationships": [],
        }

    # Check the file the way it would be, and refuse it if there is an error anywhere in it. Warnings do not count.
    merged, added, updated, touched_claims = _upsert_context(base_doc, patch_doc)
    candidate_toml = _edit_toml(text, merged) if text else _dump_toml(merged)
    val_res = validate.validate(root, context_text=candidate_toml)

    errors = [p for p in val_res["problems"] if p["code"] == validate.ERROR]
    if errors:
        lines = [f"  - [{p.get('claim') or 'context.toml'} :: {p.get('key')}] {p.get('detail')}" for p in errors]
        raise ValueError("Refusing to write invalid context.toml (fix errors and retry):\n" + "\n".join(lines))

    # A claim about a column without a unit comes back as `unverifiable`, whatever the data say. So ask for the unit
    # now, with the blocks to paste. The unit in them is left empty, because a guess would look like a fact, and an
    # empty one is refused.
    if not args.get("allow_missing_units", False) and touched_claims:
        missing_units = [
            p
            for p in val_res["problems"]
            if p["code"] == validate.WARNING
            and p.get("category") == "missing_unit"
            and p.get("claim") in touched_claims
        ]
        if missing_units:
            seen_pairs: list[tuple[str, str]] = []
            for p in missing_units:
                pair = (str(p.get("dataset", "")), str(p.get("name", "")))
                if pair not in seen_pairs and all(pair):
                    seen_pairs.append(pair)
            snippet_txt = "\n\n".join(
                f'[[variables]]\ndataset = {_toml_str(did)}\nname = {_toml_str(col)}\nunit = ""'
                for did, col in seen_pairs
            )
            raise ValueError(
                "Missing [[variables]] unit declaration(s) for newly registered claim(s) "
                "(context.toml NOT modified). Include the following [[variables]] block(s) "
                "in `toml_block`, each with its unit filled in (e.g. 'kcal/mol', "
                "or '1' for a 0/1 flag or a ratio):\n\n" + snippet_txt
            )

    atomic_write_text(ctx, candidate_toml)
    return {
        "context_toml": str(ctx),
        "status": "registered",
        "added": added,
        "updated": updated,
        "n_datasets": len(merged.get("datasets") or []),
        "n_variables": len(merged.get("variables") or []),
        "n_relationships": len(merged.get("relationships") or []),
        "n_pending": val_res["n_pending"],
        "n_warnings": val_res.get("n_warnings", 0),
    }


def _remove_entries(ctx: Path, wanted: dict[str, str]) -> None:
    """Take entries out of `context.toml`. `wanted` has a name for each section, and `section[index]` works too."""
    if not ctx.is_file():
        raise FileNotFoundError(f"no context.toml at {ctx}")
    text = ctx.read_text(encoding="utf-8")
    doc = tomllib.loads(text)
    for section, name in wanted.items():
        entries = doc.get(section) or []
        names = [_entry_name(section, e) or f"{section}[{i}]" for i, e in enumerate(entries)]
        at = [i for i in range(len(entries)) if name in (names[i], f"{section}[{i}]")]
        if not at:
            raise KeyError(f"no {name!r} in {section}; known: {', '.join(names) or 'none'}")
        doc[section] = [e for i, e in enumerate(entries) if i not in at]
    atomic_write_text(ctx, _edit_toml(text, doc))


def _remove_claim(root: Path, args: dict[str, Any]) -> dict[str, Any]:
    """Remove a claim, a dataset, a variable or the answer to a question, whichever the arguments name."""
    named = {
        section: str(args.get(key) or "").strip()
        for section, key in (
            ("relationships", "claim_id"),
            ("datasets", "dataset_id"),
            ("variables", "variable"),
            ("questions", "question_id"),
        )
    }
    if not any(named.values()):
        raise ValueError(
            "pass at least one of `claim_id`, `dataset_id`, `variable` ('dataset.name'), or `question_id`"
        )
    # Nobody else may write while the file is read, changed and written back. `clear_answer` asks for the same lock
    # itself and would wait for this one, so it has to come after the block.
    entries = {section: name for section, name in named.items() if name and section != "questions"}
    if entries:
        with only_writer(root):
            _remove_entries(root / "context.toml", entries)
    if named["questions"]:
        propose.clear_answer(root, named["questions"], rebuild_dashboard=True)
    return {
        "status": "removed",
        "context_toml": str(root / "context.toml"),
        "removed": {section: [name] if name else [] for section, name in named.items()},
    }


def _norm_rel_path(root: Path, raw: str, label: str) -> str:
    """A path inside the project in one fixed form, so that two of them can be compared. One that leads out is refused.

    `label` says in the message which argument it was.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{label} must be a non-empty relative path")
    p = Path(raw.strip())
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"{label} ({raw!r}) must be a relative path inside the project root")
    resolved = (root / p).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"{label} ({raw!r}) escapes the project root")
    rel = resolved.relative_to(root.resolve()).as_posix()
    return rel


def _paths_overlap(a: str, b: str) -> bool:
    """Whether two paths are the same, or one of them is a folder that holds the other."""
    pa = a.rstrip("/")
    pb = b.rstrip("/")
    return pa == pb or pa.startswith(pb + "/") or pb.startswith(pa + "/")


def _subagent_log_path(root: Path) -> Path:
    """The file with the briefs of subagents: `subagent_log` in `[research]` of `context.toml`, or the usual one."""
    default_rel = "research/subagents.jsonl"
    ctx = root / "context.toml"
    rel = default_rel
    if ctx.is_file():
        try:
            doc = tomllib.loads(ctx.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError):
            doc = {}
        research = doc.get("research")
        if isinstance(research, dict) and isinstance(research.get("subagent_log"), str):
            cand = research["subagent_log"].strip()
            if cand:
                rel = cand
    norm = _norm_rel_path(root, rel, "research.subagent_log")
    return root / norm


def _is_text_list(value: Any) -> bool:
    """Whether the value is a list of texts, none of them blank. The list itself can be empty."""
    return isinstance(value, list) and all(isinstance(x, str) and x.strip() for x in value)


def _is_count(value: Any, least: int) -> bool:
    """Whether the value is a whole number and not below `least`. True and False are no numbers here."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= least


def _checked_boundaries(root: Path, sid: str, tb: Any) -> dict[str, Any]:
    """The boundaries in a brief, with every path in one fixed form, or a `ValueError` that says what is wrong.

    They are the paths that the subagent may write, the ones it has to leave alone, and how many times it may call a
    tool. No path can be both.
    """
    if not isinstance(tb, dict):
        raise ValueError("`task_boundaries` must be an object with owned_paths and max_tool_calls")
    raw_owned: Any = tb.get("owned_paths")
    if not _is_text_list(raw_owned):
        raise ValueError("`task_boundaries.owned_paths` must be a list of relative path strings")
    owned = [_norm_rel_path(root, p, "task_boundaries.owned_paths") for p in raw_owned]

    raw_excl = tb.get("excluded_paths", [])
    if not _is_text_list(raw_excl):
        raise ValueError("`task_boundaries.excluded_paths` must be a list of relative path strings")
    excluded = [_norm_rel_path(root, p, "task_boundaries.excluded_paths") for p in raw_excl]

    max_calls = tb.get("max_tool_calls")
    if not _is_count(max_calls, 1):
        raise ValueError("`task_boundaries.max_tool_calls` must be a positive integer")

    for op in owned:
        for ep in excluded:
            if _paths_overlap(op, ep):
                raise ValueError(
                    f"task_boundaries conflict for {sid!r}: owned path {op!r} overlaps excluded path {ep!r}"
                )
    return {"owned_paths": owned, "excluded_paths": excluded, "max_tool_calls": max_calls}


def _checked_brief(root: Path, args: dict[str, Any]) -> dict[str, Any]:
    """The brief in the arguments, as the log keeps it, or a `ValueError` that says what is wrong with it."""
    # The four parts of the brief, and an id to find it by. An objective of fewer than 15 characters says too little,
    # and check mar-04 draws the line at the same length.
    sid = args.get("id")
    if not isinstance(sid, str) or not sid.strip():
        raise ValueError("`id` must be a non-empty string")
    sid = sid.strip()
    objective = args.get("objective")
    if not isinstance(objective, str) or len(objective.strip()) < 15:
        raise ValueError("`objective` must be a descriptive string of at least 15 characters")
    output_format = args.get("output_format")
    if not isinstance(output_format, str) or not output_format.strip():
        raise ValueError("`output_format` must be a non-empty string")
    tools_and_sources = args.get("tools_and_sources")
    if not tools_and_sources or not _is_text_list(tools_and_sources):
        raise ValueError("`tools_and_sources` must be a non-empty list of non-empty strings")
    boundaries = _checked_boundaries(root, sid, args.get("task_boundaries"))

    # The plan, and how far it got: the wave (subagents of one wave work at the same time), how much effort the
    # question is worth, the tool calls made so far, the status, and the files that came out of it.
    wave = args.get("wave", 1)
    if not _is_count(wave, 1):
        raise ValueError("`wave` must be a positive integer")
    effort_tier = str(args.get("effort_tier", "comparison"))
    if effort_tier not in ("simple", "comparison", "complex"):
        raise ValueError("`effort_tier` must be 'simple', 'comparison', or 'complex'")
    tool_calls = args.get("tool_calls", 0)
    if not _is_count(tool_calls, 0):
        raise ValueError("`tool_calls` must be a non-negative integer")
    status = str(args.get("status", "planned"))
    if status not in ("planned", "running", "completed", "failed"):
        raise ValueError("`status` must be 'planned', 'running', 'completed', or 'failed'")
    raw_arts = args.get("artifact_paths", [])
    if not _is_text_list(raw_arts):
        raise ValueError("`artifact_paths` must be a list of relative path strings")

    return {
        "id": sid,
        "wave": wave,
        "effort_tier": effort_tier,
        "objective": objective.strip(),
        "output_format": output_format.strip(),
        "tools_and_sources": [x.strip() for x in tools_and_sources],
        "task_boundaries": boundaries,
        "search_strategy": str(args.get("search_strategy", "broad_to_narrow")),
        "artifact_paths": [_norm_rel_path(root, p, "artifact_paths") for p in raw_arts],
        "tool_calls": tool_calls,
        "read_only": bool(args.get("read_only", False)),
        "status": status,
    }


def _read_subagent_log(log_path: Path) -> list[dict[str, Any]]:
    """The briefs that were written down before. The log has one JSON object per line."""
    records: list[dict[str, Any]] = []
    if not log_path.is_file():
        return records
    for lineno, line in enumerate(log_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line.strip())
        except json.JSONDecodeError as exc:
            raise ValueError(f"{log_path}:{lineno}: invalid JSON ({exc})") from exc
        if isinstance(rec, dict):
            records.append(rec)
    return records


def _refuse_shared_paths(brief: dict[str, Any], records: list[dict[str, Any]]) -> None:
    """Raise a `ValueError` if another subagent of the same wave may write one of the paths of this one.

    They work at the same time, so one would undo the work of the other.
    """
    for other in records:
        if other.get("id") == brief["id"] or other.get("wave") != brief["wave"]:
            continue
        other_tb = other.get("task_boundaries")
        other_owned = other_tb.get("owned_paths", []) if isinstance(other_tb, dict) else []
        for op in brief["task_boundaries"]["owned_paths"]:
            for oop in other_owned:
                if isinstance(oop, str) and _paths_overlap(op, oop):
                    raise ValueError(
                        f"wave {brief['wave']} collision: subagent {brief['id']!r} path {op!r} overlaps "
                        f"subagent {other.get('id')!r} path {oop!r}"
                    )


def _log_subagent(root: Path, args: dict[str, Any]) -> dict[str, Any]:
    """Write down the brief of one subagent, after checking it. A brief with the same id is replaced.

    A subagent is an AI agent that does a part of the work for another one. Its brief says what to find out, in which
    form to hand it over, what to use, and which files it may write. The best-practice checks of
    `multi_agent_research` read this log.
    """
    brief = _checked_brief(root, args)
    log_path = _subagent_log_path(root)
    records = _read_subagent_log(log_path)
    _refuse_shared_paths(brief, records)

    # Put the brief in the place of the one with its id, or at the end.
    at = next((i for i, rec in enumerate(records) if rec.get("id") == brief["id"]), None)
    if at is None:
        records.append(brief)
    else:
        records[at] = brief
    atomic_write_text(log_path, "".join(json.dumps(r) + "\n" for r in records))
    return {
        "status": "added" if at is None else "updated",
        "subagent_log": str(log_path),
        "n_records": len(records),
        "record": brief,
    }


def _context_reply(root: Path) -> dict[str, Any]:
    """The text of `context.toml` and its parts as lists.

    A file that is missing or broken gives an answer too, because this is how the assistant finds that out.
    """
    ctx = root / "context.toml"
    exists = ctx.is_file()
    text = ctx.read_text(encoding="utf-8") if exists else ""
    reply: dict[str, Any] = {"context_toml": str(ctx), "exists": exists, "text": text}
    doc: dict[str, Any] = {}
    try:
        doc = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        reply["parse_error"] = str(exc)
    return {
        **reply,
        "project": dict(doc.get("project") or {}),
        "datasets": list(doc.get("datasets") or []),
        "variables": list(doc.get("variables") or []),
        "relationships": list(doc.get("relationships") or []),
    }


def _roll_dice(root: Path, args: dict[str, Any]) -> dict[str, Any]:
    """Roll the dice of a project, write the rolls to a file in it, and say which columns the file has."""
    mod = _load_dice_lab(root)
    out_rel = str(args["out_csv"])
    out_path = (root / out_rel).resolve()
    if not out_path.is_relative_to(root):
        raise ValueError("out_csv must stay inside the experiment directory")
    roll_kwargs: dict[str, Any] = {
        "rolls_per_session": int(args.get("rolls_per_session", 10)),
        "surface": str(args.get("surface", "felt")),
        "seed": int(args.get("seed", 20261202)),
        "out_csv": out_path,
    }
    if args.get("n_sessions") is not None:
        roll_kwargs["n_sessions"] = int(args["n_sessions"])
    # Not every `dice_lab.py` can also write one file for each die, so only one that knows `per_die_dir` gets it.
    per_die_rel = str(args["per_die_dir"]).strip() if args.get("per_die_dir") else ""
    if per_die_rel:
        per_die_path = (root / per_die_rel).resolve()
        if not per_die_path.is_relative_to(root):
            raise ValueError("per_die_dir must stay inside the experiment directory")
        sig_params = inspect.signature(mod.roll_dice).parameters
        if "per_die_dir" in sig_params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()):
            roll_kwargs["per_die_dir"] = per_die_path
    rows = mod.roll_dice(args["die_ids"], **roll_kwargs)
    reply: dict[str, Any] = {
        "out_csv": out_rel,
        "n_rows": len(rows),
        "columns": list(rows[0].keys()) if rows else [],
        "die_ids": list(args["die_ids"]),
        "surface": str(args.get("surface", "felt")),
    }
    if per_die_rel:
        reply["per_die_dir"] = per_die_rel
    return reply


def _dice_statistics(root: Path, args: dict[str, Any]) -> dict[str, Any]:
    """Counts and means of the rolls in one file, as the `dice_lab.py` of the project works them out."""
    mod = _load_dice_lab(root)
    csv_path = (root / str(args["csv_path"])).resolve()
    if not csv_path.is_relative_to(root):
        raise ValueError("csv_path must stay inside the experiment directory")
    return {
        "csv_path": str(args["csv_path"]),
        "statistics": mod.get_dice_statistics(csv_path),
    }


def _verdicts_and_warnings(root: Path) -> tuple[dict[str, int], list[dict[str, Any]], list[str]]:
    """How often each verdict came out, the claims with their numbers, and the warnings about them.

    The reason and the warnings go with the verdict. An assistant that reads only this answer would otherwise report a
    claim that could not have failed as a pass. What cannot be read is left out, because the run itself went well.
    """
    verdicts: dict[str, int] = {}
    claims: list[dict[str, Any]] = []
    warnings: list[str] = []
    claims_file = root / "results" / "claims.json"
    if not claims_file.is_file():
        return verdicts, claims, warnings
    try:
        cdoc = json.loads(claims_file.read_text(encoding="utf-8"))
        verdicts = dict(cdoc.get("verdicts") or {})
        keys = ("id", "verdict", "spec_error", "why", "estimate", "ci_lo", "ci_hi", "claimed", "claimed_range")
        claims = [{k: r.get(k) for k in keys} for r in cdoc.get("relationships") or []]
        # `claims.json` has a list of warnings too, but it lacks the numbers that the project's own text gets wrong.
        # `audit` looks for those as well. Only the failed best-practice checks have to come from the file.
        found = scrutiny.audit(root)["warnings"]
        found += [w for w in cdoc.get("warnings") or [] if w.get("code") == BEST_PRACTICE]
        warnings = [" ".join(scrutiny.render(w).split()) for w in found]
    except (OSError, json.JSONDecodeError):
        pass
    return verdicts, claims, warnings


def _run_pipeline(root: Path, args: dict[str, Any]) -> dict[str, Any]:
    """Run the pipeline up to `target`, by default all of it, and say what came out. `RuntimeError` if a step fails."""
    target = str(args.get("target", "all"))
    res = workflow.run_pipeline(root, target=target)
    if not res.get("ok"):
        raise RuntimeError(
            f"Pipeline ({res.get('mode', 'pipeline')}) failed on target {target!r}:\n{res.get('error_summary', '')}"
        )
    verdicts, claims, warnings = _verdicts_and_warnings(root)
    return {
        "target": target,
        "mode": res.get("mode", "snakemake"),
        "returncode": 0,
        "verdicts": verdicts,
        "claims": claims,
        "warnings": [*(res.get("warnings") or []), *warnings],
        "dashboard": str(root / "results" / "dashboard.html"),
    }


def call_tool(default_root: Path, name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Do what one of the `TOOLS` does, and return its answer.

    Parameters
    ----------
    default_root
        The project folder, for a call that does not name one itself as `root`.
    name
        The name of the tool.
    args
        The arguments of the tool, as its `inputSchema` describes them.

    Raises
    ------
    KeyError
        If there is no such tool, if an argument that it needs is missing, or if the project has nothing
        with the name that was given.
    FileNotFoundError
        If the project lacks a file that the tool reads, such as `results/claims.json` before the first run.
    ValueError
        If the tool refuses its arguments, for example a claim that is not valid. The message says why.
    RuntimeError
        If a step of the pipeline fails.
    """
    root = _resolve_root(default_root, args)
    if name == "claimcheck_get_schema":
        return _schema_doc(root)
    if name == "claimcheck_get_context":
        return _context_reply(root)
    if name == "claimcheck_list_questions":
        return propose.refresh_questions(root)
    if name == "claimcheck_propose_experiment":
        return propose.record_answer(
            root,
            str(args["question_id"]),
            str(args["proposed_experiment"]),
            next_claim_toml=str(args.get("next_claim_toml", "")),
            expected_cost=str(args.get("expected_cost", "")),
            answered_by=str(args.get("answered_by", "mcp-operator")),
            rebuild_dashboard=True,
        )
    if name == "claimcheck_get_verdicts":
        return read_verdicts(root)
    if name == "claimcheck_validate":
        return validate.validate(root)
    if name == "claimcheck_grade":
        return grading.report(root)
    if name == "claimcheck_build_dashboard":
        out = dashboard.build(root)
        opened = dashboard.open_dashboard(out) if args.get("open_browser") else False
        return {"dashboard": str(out), "uri": out.resolve().as_uri(), "opened": opened}
    if name == "claimcheck_roll_dice":
        return _roll_dice(root, args)
    if name == "claimcheck_get_dice_statistics":
        return _dice_statistics(root, args)
    # Nobody else may write while a file is read, changed and written back. `_remove_claim` sees to that itself.
    if name == "claimcheck_register_claim":
        with only_writer(root):
            return _register_claim(root, args)
    if name == "claimcheck_remove_claim":
        return _remove_claim(root, args)
    if name == "claimcheck_run_snakemake":
        return _run_pipeline(root, args)
    if name == "claimcheck_init_project":
        target_dir = Path(str(args["directory"])).resolve() if args.get("directory") else root
        raw_csvs = args.get("csv_files")
        csv_files = list(raw_csvs) if isinstance(raw_csvs, list) else None
        return scaffold.init_project(
            target_dir,
            csv_files,
            name=(str(args["name"]) if args.get("name") else None),
            force=bool(args.get("force", False)),
        )
    if name == "claimcheck_log_subagent":
        with only_writer(root):
            return _log_subagent(root, args)
    raise KeyError(f"unknown tool {name!r}")


def handle_message(default_root: Path, msg: dict[str, Any]) -> dict[str, Any] | None:
    """Answer one message from a client.

    Parameters
    ----------
    default_root
        The project folder, for a call that does not name one itself.
    msg
        The message, already read from JSON.

    Returns
    -------
    dict or None
        The answer, or None for a message without an `id`. Such a message is a notification: it only tells the server
        something, and the client does not wait for an answer.

    Examples
    --------
    >>> handle_message(Path("."), {"jsonrpc": "2.0", "id": 1, "method": "ping"})
    {'jsonrpc': '2.0', 'id': 1, 'result': {}}
    >>> handle_message(Path("."), {"jsonrpc": "2.0", "id": 2, "method": "dance"})["error"]
    {'code': -32601, 'message': "method not found: 'dance'"}
    """
    # The numbers of the errors here and in `serve` are those of JSON-RPC 2.0, section 5.1.
    if not isinstance(msg, dict):
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "a request is one JSON object"}}
    method = msg.get("method")
    req_id = msg.get("id")
    if req_id is None:
        return None

    def ok(result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def err(code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    # The first message of every client. It says which version of MCP it speaks, and gets the same one back.
    if method == "initialize":
        params = msg.get("params") or {}
        proto = str(params.get("protocolVersion") or PROTOCOL_VERSION)
        return ok(
            {
                "protocolVersion": proto,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            }
        )
    if method == "ping":
        return ok({})
    if method == "tools/list":
        # Only the project of the dice tutorial has dice to roll.
        has_dice = (default_root / "dice_lab.py").is_file()
        return ok({"tools": [tool for tool in TOOLS if has_dice or "dice" not in tool["name"]]})
    # An error in a tool is an answer like any other, marked with `isError`. So the assistant can read what went wrong
    # and try again.
    if method == "tools/call":
        params = msg.get("params") or {}
        name = str(params.get("name", ""))
        args = params.get("arguments") or {}
        try:
            res = call_tool(default_root, name, args)
        except Exception as exc:
            return ok(
                {
                    "isError": True,
                    "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                }
            )
        return ok(
            {
                "isError": False,
                "content": [{"type": "text", "text": json.dumps(res, indent=2, default=str)}],
            }
        )
    return err(-32601, f"method not found: {method!r}")


def serve(default_root: Path, stdin: TextIO | None = None, stdout: TextIO | None = None) -> int:
    """Answer messages, one per line, until the input ends.

    Parameters
    ----------
    default_root
        The project folder, for a call that does not name one itself.
    stdin, stdout
        Where the messages come from, and where the answers go. By default the standard input and output.

    Returns
    -------
    int
        The exit status of the command, which is always 0.
    """
    out = stdout or sys.stdout
    for line in stdin or sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            resp: dict[str, Any] | None = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"parse error: {exc}"},
            }
        else:
            resp = handle_message(default_root, msg)
        # Send each answer at once, because the client waits for it.
        if resp is not None:
            out.write(json.dumps(resp) + "\n")
            out.flush()
    return 0


def _self_test_mcp(py_exe: str, extra_env: dict[str, str], exp_root: Path) -> None:
    """Start the server as a client would, and raise an error if it does not answer the first message."""
    init_req = (
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "selftest", "version": "0"},
                },
            }
        )
        + "\n"
    )
    # Give up after 15 seconds.
    r = subprocess.run(
        [py_exe, "-m", "claimcheck.mcp_server", str(exp_root)],
        input=init_req,
        capture_output=True,
        text=True,
        env={**os.environ, **extra_env},
        timeout=15,
    )
    if r.returncode != 0 or not r.stdout.strip():
        snippet = (r.stderr or r.stdout).strip()[:400]
        raise RuntimeError(f"MCP self-test failed (rc={r.returncode}): {snippet}")
    resp = json.loads(r.stdout.strip().splitlines()[0])
    if "result" not in resp or "serverInfo" not in resp["result"]:
        raise RuntimeError(f"MCP self-test returned unexpected response: {resp}")


def _update_mcp_json(path: Path, name: str, entry: dict[str, Any] | None) -> None:
    """Put this server into a `.mcp.json` in the place of an old entry, or take it out if `entry` is None.

    A file without any server in it is deleted.
    """
    doc = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    servers = doc.setdefault("mcpServers", {})
    was_listed = servers.pop(name, None) is not None
    if entry is not None:
        servers[name] = entry
    if not servers:
        path.unlink(missing_ok=True)
    elif entry is not None or was_listed:
        atomic_write_text(path, json.dumps(doc, indent=2) + "\n")


def _register_in_claude_code(
    claude_exe: str, name: str, scope: str, py: str, extra_env: dict[str, str], root: Path
) -> None:
    """Register the server with the `claude` command. `RuntimeError` if that refuses it."""
    # First take out every older registration with this name, so that the new one is the only one. A `local` one
    # belongs to the folder where it was made, and that can have been the home folder. A `project` one is the entry in
    # `.mcp.json`. Where there is nothing to remove, the command fails, and that does not matter.
    clean_targets = [("local", root), ("user", root), ("project", root)]
    home_dir = Path.home()
    if home_dir.is_dir() and home_dir.resolve() != root:
        clean_targets.insert(0, ("local", home_dir))
    for rm_scope, cwd_path in clean_targets:
        subprocess.run(
            [claude_exe, "mcp", "remove", "-s", rm_scope, name],
            cwd=str(cwd_path),
            capture_output=True,
            text=True,
        )

    server = [py, "-m", "claimcheck.mcp_server", str(root)]
    env = [word for key, value in extra_env.items() for word in ("--env", f"{key}={value}")]
    add = subprocess.run(
        [claude_exe, "mcp", "add", "-s", scope, name, *env, "--", *server],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=20,
    )
    if add.returncode != 0:
        detail = (add.stderr or add.stdout).strip()[:400]
        raise RuntimeError(f"claude mcp add failed: {detail}")


def connect_claude_mcp(
    exp_root: Path | str,
    *,
    py_exe: str | None = None,
    name: str = "claimcheck",
    write_mcp_json: bool = False,
    scope: str = "local",
) -> dict[str, Any]:
    """Register the server for one project in Claude Code, after testing that it starts.

    A `.mcp.json` in the project is another way to tell Claude Code about a server, but Claude Code asks whether to
    trust such a file. The scopes `local` and `user` need no file. So by default the entry for this server is taken out
    of it, and the file is deleted if no other server is in it.

    Parameters
    ----------
    exp_root
        The project folder.
    py_exe
        The Python that runs the server. By default it is the one that runs this function.
    name
        What to call the server in Claude Code.
    write_mcp_json
        Write the entry into `.mcp.json` as well, whatever the scope is.
    scope
        Who gets the server: `local` is you in this project, `user` is you in every project, and `project` is everybody
        who works on this project, through `.mcp.json`. These are the scopes of `claude mcp add`.

    Returns
    -------
    dict
        What was done. The text under `claude` says whether the server is registered: without a `claude` command on
        this computer it is only tested.

    Raises
    ------
    ValueError
        If `scope` is none of the three.
    RuntimeError
        If the server does not answer the way it should, or if Claude Code refuses it.
    subprocess.TimeoutExpired
        If the server takes more than 15 seconds to answer, or Claude Code more than 20 to register it.
    """
    if scope not in ("local", "user", "project"):
        raise ValueError(f"invalid scope {scope!r}; choose 'local', 'user', or 'project'")
    root = Path(exp_root).resolve()
    py = py_exe or sys.executable
    # A checkout has to be named to the server. An installed claimcheck is found without that, unless it is one that
    # PYTHONPATH leads to, as after `module load` on a cluster.
    folder = workflow.checkout() or os.environ.get("PYTHONPATH")
    extra_env = {"PYTHONPATH": folder} if folder else {}
    _self_test_mcp(py, extra_env, root)

    mcp_json_path = root / ".mcp.json"
    _update_mcp_json(mcp_json_path, name, None)

    claude_exe = shutil.which("claude")
    if claude_exe:
        _register_in_claude_code(claude_exe, name, scope, py, extra_env, root)
        claude_status = f"registered `{name}` in Claude Code ({scope} scope) using {py}"
    else:
        suffix = "wrote .mcp.json" if write_mcp_json else "self-test passed; .mcp.json not written"
        claude_status = f"claude CLI not found on PATH ({suffix})"

    # Last, because the clean-up before the registration also takes the entry out of the file.
    if write_mcp_json:
        entry = {"command": py, "args": ["-m", "claimcheck.mcp_server", str(root)], "env": extra_env}
        _update_mcp_json(mcp_json_path, name, entry)

    return {
        "ok": True,
        "name": name,
        "python": py,
        "root": str(root),
        "scope": scope,
        "mcp_json": str(mcp_json_path) if write_mcp_json else None,
        "claude": claude_status,
    }


def main(argv: list[str] | None = None) -> int:
    """Answer messages for one project, or register the server in Claude Code with `--connect`."""
    ap = argparse.ArgumentParser(
        prog="python -m claimcheck.mcp_server",
        description="Run or auto-connect the stdlib MCP stdio server for claimcheck.",
    )
    ap.add_argument(
        "root",
        type=Path,
        nargs="?",
        default=Path.cwd(),
        help="default experiment directory (default: current working directory)",
    )
    ap.add_argument(
        "--connect",
        action="store_true",
        help="self-test and auto-register with Claude Code (local scope by default)",
    )
    ap.add_argument(
        "--write-mcp-json",
        action="store_true",
        help="with --connect, also write .mcp.json in the experiment directory",
    )
    ap.add_argument(
        "--scope",
        choices=("local", "user", "project"),
        default="local",
        help="Claude Code MCP registration scope (default: local)",
    )
    a = ap.parse_args(argv)
    if a.connect:
        info = connect_claude_mcp(a.root, write_mcp_json=a.write_mcp_json, scope=a.scope)
        print(json.dumps(info, indent=2))
        return 0
    return serve(a.root.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
