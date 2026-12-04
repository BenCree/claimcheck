"""Pure-stdlib Model Context Protocol (MCP) stdio server for claimcheck.

Allows any MCP-capable LLM or operator (Antigravity, Claude Desktop, Claude Code,
Cursor, VS Code) to inspect verdicts, read open questions, register/update/remove
claims with pre-flight schema validation, run the adjudication pipeline, and write
proposed experiments directly next to each question in results/proposals.json and
results/dashboard.html.

    python -m claimcheck.mcp_server <experiment-dir>
    python -m claimcheck.mcp_server <experiment-dir> --connect

Needs only the Python standard library; speaks JSON-RPC 2.0 over newline-delimited
stdin/stdout (MCP protocolVersion 2024-11-05).
"""
from __future__ import annotations

import argparse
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
from typing import Any, TextIO

if sys.version_info < (3, 11):
    sys.stderr.write(
        f"ERROR: claimcheck.mcp_server requires Python >= 3.11 "
        f"(got {sys.version_info.major}.{sys.version_info.minor} at {sys.executable}). "
        "Re-register the MCP server with the full path to your Python 3.12 interpreter "
        "(e.g. `claude mcp remove -s local claimcheck && claude mcp add -s local claimcheck "
        "--env PYTHONPATH=... -- $(which python) -m claimcheck.mcp_server ...`).\n"
    )
    raise SystemExit(2)

from claimcheck import dashboard, grading, propose, validate, workflow
from claimcheck._io import atomic_write_text
from claimcheck.datasets import LEVELS
from claimcheck.relate import ESTIMATORS

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "claimcheck", "version": "0.1.0"}
_BARE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_ALLOWED_PATCH_SECTIONS = frozenset({
    "project", "datasets", "variables", "relationships", "belief", "jobs", "units",
})

_REGISTER_CLAIM_DESC = (
    "Upsert [[datasets]], [[variables]], and/or [[relationships]] blocks into context.toml "
    "after full schema and header validation (rejects broken declarations before writing). "
    "Required keys — [[datasets]]: `id`, `origin` ('computed' or 'manual'), "
    "`files` (['data/...csv']); [[variables]]: `dataset` (dataset id), `name` (CSV column), "
    "`unit` (e.g. 'number' or '1'); [[relationships]]: unique `id`, `x` ('dataset.column'), "
    "`y` ('dataset.column'), `kind` ('value' or 'correlation'), `method`, `claimed` (number) "
    "or `claimed_range` ([lo, hi] using bare -inf/inf), and `resampling_unit` (bare column, "
    "e.g. 'session'). Re-declaring an existing dataset id, variable (dataset, name), or "
    "relationship id replaces the old block in place."
)

_ROOT_PROP = {"type": "string", "description": "Optional experiment directory override."}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "claimcheck_get_schema",
        "description": (
            "Return the complete context.toml schema rules, valid method -> kind mappings, "
            "method-specific required keys, CSV columns produced by dice_lab.roll_dice(), and "
            "copy-paste TOML examples (mean, binomial_count, mean_diff, pool_check, pearson "
            "known answer, fair control)."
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
            "controls, missing surface comparisons, open belief assumptions) and recorded answers."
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
                    "type": "string", "description": "Question ID from claimcheck_list_questions.",
                },
                "proposed_experiment": {
                    "type": "string", "description": "Concise experiment proposal.",
                },
                "next_claim_toml": {
                    "type": "string", "description": "Optional candidate [[relationships]] TOML.",
                },
                "expected_cost": {
                    "type": "string", "description": "Optional runtime/compute cost estimate.",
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
        "description": (
            "Rebuild the self-contained phosphor-terminal HTML dashboard (one figure per "
            "claim + open Q&A)."
        ),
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
            "Allowed experiment procedure 1: call dice_lab.roll_dice() on 1 to 3 dice at once "
            "(enforces the 3-dice instrument limit), write a CSV under data/, and return the "
            "written row count and exact CSV column names."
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
                    "type": "integer", "default": 60,
                    "description": "Number of independent sessions.",
                },
                "rolls_per_session": {
                    "type": "integer", "default": 10,
                    "description": "Rolls per die per session.",
                },
                "surface": {
                    "type": "string", "default": "felt",
                    "description": "Rolling surface ('felt' or 'glass').",
                },
                "seed": {"type": "integer", "default": 20261202, "description": "Random seed."},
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
            "Allowed experiment procedure 2: call dice_lab.get_dice_statistics() on a roll CSV "
            "for descriptive counts and means (not verdicts)."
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
                    "description": (
                        "Valid TOML declaring [[datasets]], [[variables]], [[relationships]]."
                    ),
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
            "figures, emit metadata/ontology files, and rebuild results/dashboard.html."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "root": _ROOT_PROP,
                "target": {
                    "type": "string", "default": "all",
                    "description": "Pipeline target (default: all).",
                },
            },
        },
    },
]


# ---- Canonical stdlib TOML serializer ------------------------------------------------------------
def _toml_quote_str(s: str) -> str:
    esc: list[str] = ['"']
    for ch in s:
        code = ord(ch)
        if ch == "\\":
            esc.append("\\\\")
        elif ch == '"':
            esc.append('\\"')
        elif ch == "\b":
            esc.append("\\b")
        elif ch == "\t":
            esc.append("\\t")
        elif ch == "\n":
            esc.append("\\n")
        elif ch == "\f":
            esc.append("\\f")
        elif ch == "\r":
            esc.append("\\r")
        elif code < 0x20 or code == 0x7F:
            esc.append(f"\\u{code:04x}")
        else:
            esc.append(ch)
    esc.append('"')
    return "".join(esc)


def _toml_key(k: str) -> str:
    return k if _BARE_KEY_RE.match(k) else _toml_quote_str(k)


def _dotted_path(parts: list[str]) -> str:
    return ".".join(_toml_key(p) for p in parts)


def _is_table_array(v: Any) -> bool:
    return isinstance(v, list) and len(v) > 0 and all(isinstance(x, dict) for x in v)


def _toml_value(v: Any) -> str:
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
        return _toml_quote_str(v)
    if isinstance(v, (datetime, date, time)):
        return v.isoformat()
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        inner = ", ".join(f"{_toml_key(str(k))} = {_toml_value(val)}" for k, val in v.items())
        return "{ " + inner + " }"
    raise TypeError(f"unsupported TOML value {v!r} ({type(v).__name__})")


def _emit_table(prefix: list[str], tbl: dict[str, Any], out: list[str], header: bool) -> None:
    scalars = [(k, v) for k, v in tbl.items() if not isinstance(v, dict) and not _is_table_array(v)]
    subtables = [(k, v) for k, v in tbl.items() if isinstance(v, dict)]
    arr_tables = [(k, v) for k, v in tbl.items() if _is_table_array(v)]

    if header and (scalars or (not subtables and not arr_tables)):
        out.append(f"[{_dotted_path(prefix)}]")
    for k, v in scalars:
        out.append(f"{_toml_key(k)} = {_toml_value(v)}")
    if header and (scalars or (not subtables and not arr_tables)):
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
    preferred = ("project", "datasets", "variables", "relationships", "belief", "jobs")
    ordered_keys = [k for k in preferred if k in doc] + [k for k in doc if k not in preferred]
    ordered_doc = {k: doc[k] for k in ordered_keys}

    out: list[str] = []
    # Top-level scalars and empty arrays MUST precede the first [table] header in TOML.
    top_scalars = [
        (k, v) for k, v in ordered_doc.items()
        if not isinstance(v, dict) and not _is_table_array(v)
    ]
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

    text = "\n".join(out).strip() + "\n"
    tomllib.loads(text)
    return text


# ---- Schema helper -------------------------------------------------------------------------------
def _schema_doc(root: Path) -> dict[str, Any]:
    methods = {m: ESTIMATORS[m][1] for m in sorted(ESTIMATORS)}
    dice_info: dict[str, Any] = {
        "default_columns": [
            "die_id", "surface", "session", "roll_id", "face", "face_copy", "is_six",
        ],
        "max_dice_per_call": 3,
        "surfaces": ["felt", "glass"],
    }
    if (root / "dice_lab.py").is_file():
        try:
            mod = _load_dice_lab(root)
            dice_info["dice_ids"] = list(getattr(mod, "DICE_IDS", ()))
            dice_info["surfaces"] = list(getattr(mod, "SURFACES", ("felt", "glass")))
            dice_info["supports_per_die_dir"] = (
                "per_die_dir" in inspect.signature(mod.roll_dice).parameters
            )
        except Exception:  # noqa: BLE001
            pass

    return {
        "sections": {
            "project": {"required": ["name"], "optional": ["title", "description", "license"]},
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
                    "entry with a non-empty `unit` (e.g. 'number' for face, '1' for 0/1 flags)."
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
            "mean": "kind='value', x=y ('dataset.face'), claimed=3.5, resampling_unit='session'",
            "fraction": "kind='value', x=y ('dataset.is_six'), bootstrap CI over resampling_unit",
            "binomial_count": (
                "kind='value', x=y, exact Clopper-Pearson CI on ONE 0/1 row per resampling_unit; "
                "optional p_null strictly in (0, 1)"
            ),
            "mean_diff": (
                "kind='value', x='dataset.group_01' (must be 0/1), y='dataset.face', claimed=0.0, "
                "resampling_unit='session'"
            ),
            "pool_check": (
                "kind='value', x=y, group='session', resampling_unit='session', "
                "protocol='surface', claimed=1 (no claimed_range)"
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
        "dice_lab": dice_info,
        "examples": {
            "mean": (
                '[[datasets]]\nid = "die_04"\norigin = "computed"\nlevel = "toy"\n'
                'files = ["data/die_04_felt.csv"]\n\n'
                '[[variables]]\ndataset = "die_04"\nname = "face"\nunit = "number"\n\n'
                '[[relationships]]\nid = "D04_die_04_fair_felt"\nx = "die_04.face"\n'
                'y = "die_04.face"\nkind = "value"\nmethod = "mean"\nclaimed = 3.5\n'
                'resampling_unit = "session"\nevidence.source = "Fair die null mean 3.5."\n'
            ),
            "binomial_count": (
                '[[datasets]]\nid = "die_04_sess"\norigin = "computed"\nlevel = "toy"\n'
                'files = ["data/die_04_sessions.csv"]\n\n'
                '[[variables]]\ndataset = "die_04_sess"\nname = "above_fair"\nunit = "1"\n\n'
                '[[relationships]]\nid = "BC1_die_04_sessions"\n'
                'x = "die_04_sess.above_fair"\ny = "die_04_sess.above_fair"\n'
                'kind = "value"\nmethod = "binomial_count"\nclaimed_range = [0.5, 1.0]\n'
                'resampling_unit = "session"\n'
            ),
            "mean_diff": (
                '[[datasets]]\nid = "d7_surf"\norigin = "computed"\nlevel = "toy"\n'
                'files = ["data/die_07_glass_vs_felt.csv"]\n\n'
                '[[variables]]\ndataset = "d7_surf"\nname = "is_glass"\nunit = "1"\n\n'
                '[[variables]]\ndataset = "d7_surf"\nname = "face"\nunit = "number"\n\n'
                '[[relationships]]\nid = "P2_die_07_glass_minus_felt"\n'
                'x = "d7_surf.is_glass"\ny = "d7_surf.face"\nkind = "value"\n'
                'method = "mean_diff"\nclaimed = 0.0\nresampling_unit = "session"\n'
            ),
            "pool_check": (
                '[[relationships]]\nid = "P1_die_07_surface_pool_check"\n'
                'x = "d7_surf.face"\ny = "d7_surf.face"\nkind = "value"\n'
                'method = "pool_check"\ngroup = "session"\nprotocol = "surface"\n'
                'claimed = 1\nresampling_unit = "session"\n'
            ),
            "pearson_known_answer": (
                '[[variables]]\ndataset = "die_04"\nname = "face_copy"\nunit = "number"\n\n'
                '[[relationships]]\nid = "KA1_face_copy_KNOWN_ANSWER"\n'
                'x = "die_04.face"\ny = "die_04.face_copy"\nkind = "correlation"\n'
                'method = "pearson"\nclaimed = 1.0\nresampling_unit = "session"\n'
                'evidence.source = "Known answer: exact copy equals 1.0."\n'
            ),
            "fair_control": (
                '[[relationships]]\nid = "CTL1_fair_die_01_vs_03_CONTROL"\n'
                'x = "d1_vs_d3.is_first_die"\ny = "d1_vs_d3.face"\nkind = "value"\n'
                'method = "mean_diff"\nclaimed = 0.0\nresampling_unit = "session"\n'
                'evidence.source = "Control: two fair dice on felt have zero mean difference."\n'
            ),
        },
    }


def _load_dice_lab(root: Path):
    lab_path = root / "dice_lab.py"
    if not lab_path.is_file():
        raise FileNotFoundError(f"no dice_lab.py in {root}")
    spec = importlib.util.spec_from_file_location("claimcheck_dice_lab", lab_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {lab_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _resolve_root(default_root: Path, args: dict[str, Any]) -> Path:
    return Path(args["root"]).resolve() if args.get("root") else default_root.resolve()


def _upsert_context(
    base_doc: dict[str, Any], patch_doc: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, list[str]], dict[str, list[str]], set[str]]:
    unexpected = set(patch_doc) - _ALLOWED_PATCH_SECTIONS
    if unexpected:
        bad = ", ".join(sorted(unexpected))
        raise ValueError(
            f"toml_block has top-level keys ({bad}) outside [[datasets]], [[variables]], "
            "or [[relationships]]; wrap entries in the appropriate [[...]] table header"
        )

    merged: dict[str, Any] = {
        k: (list(v) if isinstance(v, list) else dict(v) if isinstance(v, dict) else v)
        for k, v in base_doc.items()
    }
    merged.setdefault("datasets", [])
    merged.setdefault("variables", [])
    merged.setdefault("relationships", [])

    added: dict[str, list[str]] = {"datasets": [], "variables": [], "relationships": []}
    updated: dict[str, list[str]] = {"datasets": [], "variables": [], "relationships": []}
    touched_claims: set[str] = set()

    if "project" in patch_doc:
        if not isinstance(patch_doc["project"], dict):
            raise ValueError("[project] in toml_block must be a table")
        proj = dict(merged.get("project") or {})
        proj.update(patch_doc["project"])
        merged["project"] = proj

    if "datasets" in patch_doc:
        if not isinstance(patch_doc["datasets"], list):
            raise ValueError("`datasets` in toml_block must use [[datasets]] array-of-tables")
        ds_list = list(merged.get("datasets") or [])
        for nd in patch_doc["datasets"]:
            did = nd.get("id") if isinstance(nd, dict) else None
            if isinstance(did, str) and did.strip():
                idx = next(
                    (
                        i for i, d in enumerate(ds_list)
                        if isinstance(d, dict) and d.get("id") == did
                    ),
                    None,
                )
                if idx is not None:
                    ds_list[idx] = nd
                    updated["datasets"].append(did)
                else:
                    ds_list.append(nd)
                    added["datasets"].append(did)
            else:
                ds_list.append(nd)
        merged["datasets"] = ds_list

    if "variables" in patch_doc:
        if not isinstance(patch_doc["variables"], list):
            raise ValueError("`variables` in toml_block must use [[variables]] array-of-tables")
        var_list = list(merged.get("variables") or [])
        for nv in patch_doc["variables"]:
            vds = nv.get("dataset") if isinstance(nv, dict) else None
            vnm = nv.get("name") if isinstance(nv, dict) else None
            if isinstance(vds, str) and vds.strip() and isinstance(vnm, str) and vnm.strip():
                vkey = f"{vds}.{vnm}"
                idx = next(
                    (
                        i for i, v in enumerate(var_list)
                        if isinstance(v, dict)
                        and v.get("dataset") == vds
                        and v.get("name") == vnm
                    ),
                    None,
                )
                if idx is not None:
                    var_list[idx] = nv
                    updated["variables"].append(vkey)
                else:
                    var_list.append(nv)
                    added["variables"].append(vkey)
            else:
                var_list.append(nv)
        merged["variables"] = var_list

    if "relationships" in patch_doc:
        if not isinstance(patch_doc["relationships"], list):
            raise ValueError(
                "`relationships` in toml_block must use [[relationships]] array-of-tables"
            )
        rel_list = list(merged.get("relationships") or [])
        for nr in patch_doc["relationships"]:
            cid = nr.get("id") if isinstance(nr, dict) else None
            if isinstance(cid, str) and cid.strip():
                touched_claims.add(cid)
                idx = next(
                    (
                        i for i, r in enumerate(rel_list)
                        if isinstance(r, dict) and r.get("id") == cid
                    ),
                    None,
                )
                if idx is not None:
                    rel_list[idx] = nr
                    updated["relationships"].append(cid)
                else:
                    rel_list.append(nr)
                    added["relationships"].append(cid)
            else:
                touched_claims.add("<no id>")
                rel_list.append(nr)
        merged["relationships"] = rel_list

    for sec in ("belief", "jobs", "units"):
        if sec in patch_doc:
            if not isinstance(patch_doc[sec], dict):
                merged[sec] = patch_doc[sec]
            elif sec == "belief" and isinstance(merged.get("belief"), dict):
                b_cur = dict(merged["belief"])
                b_new = patch_doc["belief"]
                if "rests_on" in b_new and isinstance(b_new["rests_on"], dict):
                    ro = dict(b_cur.get("rests_on") or {})
                    ro.update(b_new["rests_on"])
                    b_cur["rests_on"] = ro
                if "nodes" in b_new and isinstance(b_new["nodes"], list):
                    nodes = list(b_cur.get("nodes") or [])
                    for nn in b_new["nodes"]:
                        nid = nn.get("id") if isinstance(nn, dict) else None
                        nidx = next(
                            (
                                i for i, x in enumerate(nodes)
                                if isinstance(x, dict) and x.get("id") == nid
                            ),
                            None,
                        ) if nid else None
                        if nidx is not None:
                            nodes[nidx] = nn
                        else:
                            nodes.append(nn)
                    b_cur["nodes"] = nodes
                if "claims" in b_new and isinstance(b_new["claims"], list):
                    bclaims = list(b_cur.get("claims") or [])
                    for nc in b_new["claims"]:
                        ckey = (
                            (nc.get("subject"), nc.get("predicate"), nc.get("object"))
                            if isinstance(nc, dict) else None
                        )
                        cidx = next(
                            (
                                i for i, x in enumerate(bclaims)
                                if isinstance(x, dict)
                                and (x.get("subject"), x.get("predicate"), x.get("object")) == ckey
                            ),
                            None,
                        ) if ckey and all(ckey) else None
                        if cidx is not None:
                            bclaims[cidx] = nc
                        else:
                            bclaims.append(nc)
                    b_cur["claims"] = bclaims
                merged["belief"] = b_cur
            else:
                cur_sec = dict(merged.get(sec) or {})
                cur_sec.update(patch_doc[sec])
                merged[sec] = cur_sec

    return merged, added, updated, touched_claims


def _register_claim(root: Path, args: dict[str, Any]) -> dict[str, Any]:
    block = str(args.get("toml_block", "")).strip()
    if not block:
        raise ValueError("toml_block is empty")
    try:
        patch_doc = tomllib.loads(block)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"invalid TOML syntax in toml_block: {exc}") from exc

    ctx = root / "context.toml"
    if ctx.is_file():
        base_doc = tomllib.loads(ctx.read_text(encoding="utf-8"))
    else:
        base_doc = {
            "project": {"name": root.name},
            "datasets": [],
            "variables": [],
            "relationships": [],
        }

    merged, added, updated, touched_claims = _upsert_context(base_doc, patch_doc)
    candidate_toml = _dump_toml(merged)
    val_res = validate.validate(root, context_text=candidate_toml)

    errors = [p for p in val_res["problems"] if p["code"] == validate.ERROR]
    if errors:
        lines = [
            f"  - [{p.get('claim') or 'context.toml'} :: {p.get('key')}] {p.get('detail')}"
            for p in errors
        ]
        raise ValueError(
            "Refusing to write invalid context.toml (fix errors and retry):\n" + "\n".join(lines)
        )

    if not args.get("allow_missing_units", False) and touched_claims:
        missing_units = [
            p for p in val_res["problems"]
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
            snippets = []
            for did, col in seen_pairs:
                unit_hint = "number" if col in ("face", "face_copy") else "1"
                snippets.append(
                    f'[[variables]]\ndataset = "{did}"\nname = "{col}"\nunit = "{unit_hint}"'
                )
            snippet_txt = "\n\n".join(snippets)
            raise ValueError(
                "Missing [[variables]] unit declaration(s) for newly registered claim(s) "
                "(context.toml NOT modified). Include the following [[variables]] block(s) "
                "in `toml_block`:\n\n" + snippet_txt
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


def _remove_claim(root: Path, args: dict[str, Any]) -> dict[str, Any]:
    claim_id = str(args.get("claim_id") or "").strip()
    dataset_id = str(args.get("dataset_id") or "").strip()
    variable = str(args.get("variable") or "").strip()
    question_id = str(args.get("question_id") or "").strip()

    if not any((claim_id, dataset_id, variable, question_id)):
        raise ValueError(
            "pass at least one of `claim_id`, `dataset_id`, `variable` ('dataset.name'), "
            "or `question_id`"
        )

    removed: dict[str, list[str]] = {
        "relationships": [], "datasets": [], "variables": [], "questions": [],
    }
    ctx = root / "context.toml"

    if any((claim_id, dataset_id, variable)):
        if not ctx.is_file():
            raise FileNotFoundError(f"no context.toml at {ctx}")
        doc = tomllib.loads(ctx.read_text(encoding="utf-8"))

        if claim_id:
            rels = list(doc.get("relationships") or [])
            kept_r = [
                r for idx, r in enumerate(rels)
                if not (
                    isinstance(r, dict)
                    and (r.get("id") == claim_id or f"relationships[{idx}]" == claim_id)
                )
            ]
            if len(kept_r) == len(rels):
                known_r = [
                    str(r.get("id") or f"relationships[{i}]")
                    for i, r in enumerate(rels) if isinstance(r, dict)
                ]
                raise KeyError(
                    f"unknown claim_id {claim_id!r}; known: {', '.join(known_r) or 'none'}"
                )
            doc["relationships"] = kept_r
            removed["relationships"].append(claim_id)

        if dataset_id:
            dss = list(doc.get("datasets") or [])
            kept_d = [
                d for idx, d in enumerate(dss)
                if not (
                    isinstance(d, dict)
                    and (d.get("id") == dataset_id or f"datasets[{idx}]" == dataset_id)
                )
            ]
            if len(kept_d) == len(dss):
                known_d = [
                    str(d.get("id") or f"datasets[{i}]")
                    for i, d in enumerate(dss) if isinstance(d, dict)
                ]
                raise KeyError(
                    f"unknown dataset_id {dataset_id!r}; known: {', '.join(known_d) or 'none'}"
                )
            doc["datasets"] = kept_d
            removed["datasets"].append(dataset_id)

        if variable:
            vds, dot, vnm = variable.partition(".")
            vlist = list(doc.get("variables") or [])
            kept_v = [
                v for idx, v in enumerate(vlist)
                if not (
                    isinstance(v, dict)
                    and (
                        f"variables[{idx}]" == variable
                        or v.get("id") == variable
                        or f"{v.get('dataset')}.{v.get('name')}" == variable
                        or (bool(dot) and v.get("dataset") == vds and v.get("name") == vnm)
                    )
                )
            ]
            if len(kept_v) == len(vlist):
                known_v = [
                    (
                        f"{v.get('dataset')}.{v.get('name')}"
                        if v.get("dataset") and v.get("name")
                        else f"variables[{i}]"
                    )
                    for i, v in enumerate(vlist) if isinstance(v, dict)
                ]
                raise KeyError(
                    f"unknown variable {variable!r}; known: {', '.join(known_v) or 'none'}"
                )
            doc["variables"] = kept_v
            removed["variables"].append(variable)

        atomic_write_text(ctx, _dump_toml(doc))

    if question_id:
        propose.clear_answer(root, question_id, rebuild_dashboard=True)
        removed["questions"].append(question_id)

    return {"status": "removed", "context_toml": str(ctx), "removed": removed}


def call_tool(default_root: Path, name: str, args: dict[str, Any]) -> dict[str, Any]:
    root = _resolve_root(default_root, args)
    if name == "claimcheck_get_schema":
        return _schema_doc(root)
    if name == "claimcheck_get_context":
        ctx = root / "context.toml"
        if not ctx.is_file():
            return {
                "context_toml": str(ctx),
                "exists": False,
                "text": "",
                "project": {},
                "datasets": [],
                "variables": [],
                "relationships": [],
            }
        text = ctx.read_text(encoding="utf-8")
        try:
            doc = tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            return {
                "context_toml": str(ctx),
                "exists": True,
                "text": text,
                "parse_error": str(exc),
                "project": {},
                "datasets": [],
                "variables": [],
                "relationships": [],
            }
        return {
            "context_toml": str(ctx),
            "exists": True,
            "text": text,
            "project": dict(doc.get("project") or {}),
            "datasets": list(doc.get("datasets") or []),
            "variables": list(doc.get("variables") or []),
            "relationships": list(doc.get("relationships") or []),
        }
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
        p = root / "results" / "claims.json"
        if not p.is_file():
            raise FileNotFoundError(f"no verdicts file at {p}")
        return json.loads(p.read_text(encoding="utf-8"))
    if name == "claimcheck_validate":
        return validate.validate(root)
    if name == "claimcheck_grade":
        return grading.report(root)
    if name == "claimcheck_build_dashboard":
        out = dashboard.build(root)
        opened = dashboard.open_dashboard(out) if args.get("open_browser") else False
        return {"dashboard": str(out), "uri": out.resolve().as_uri(), "opened": opened}
    if name == "claimcheck_roll_dice":
        mod = _load_dice_lab(root)
        out_rel = str(args["out_csv"])
        out_path = (root / out_rel).resolve()
        if not out_path.is_relative_to(root):
            raise ValueError("out_csv must stay inside the experiment directory")
        roll_kwargs: dict[str, Any] = {
            "n_sessions": int(args.get("n_sessions", 60)),
            "rolls_per_session": int(args.get("rolls_per_session", 10)),
            "surface": str(args.get("surface", "felt")),
            "seed": int(args.get("seed", 20261202)),
            "out_csv": out_path,
        }
        per_die_rel = str(args["per_die_dir"]).strip() if args.get("per_die_dir") else ""
        if per_die_rel:
            per_die_path = (root / per_die_rel).resolve()
            if not per_die_path.is_relative_to(root):
                raise ValueError("per_die_dir must stay inside the experiment directory")
            sig_params = inspect.signature(mod.roll_dice).parameters
            if "per_die_dir" in sig_params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
            ):
                roll_kwargs["per_die_dir"] = per_die_path
        rows = mod.roll_dice(args["die_ids"], **roll_kwargs)
        result_roll: dict[str, Any] = {
            "out_csv": out_rel,
            "n_rows": len(rows),
            "columns": list(rows[0].keys()) if rows else [],
            "die_ids": list(args["die_ids"]),
            "surface": str(args.get("surface", "felt")),
        }
        if per_die_rel:
            result_roll["per_die_dir"] = per_die_rel
        return result_roll
    if name == "claimcheck_get_dice_statistics":
        mod = _load_dice_lab(root)
        csv_path = (root / str(args["csv_path"])).resolve()
        if not csv_path.is_relative_to(root):
            raise ValueError("csv_path must stay inside the experiment directory")
        return {
            "csv_path": str(args["csv_path"]),
            "statistics": mod.get_dice_statistics(csv_path),
        }
    if name == "claimcheck_register_claim":
        return _register_claim(root, args)
    if name == "claimcheck_remove_claim":
        return _remove_claim(root, args)
    if name == "claimcheck_run_snakemake":
        target = str(args.get("target", "all"))
        res = workflow.run_pipeline(root, target=target)
        if not res.get("ok"):
            raise RuntimeError(
                f"Pipeline ({res.get('mode', 'pipeline')}) failed on target {target!r}:\n"
                f"{res.get('error_summary', '')}"
            )
        verdicts_summary: dict[str, int] = {}
        claims_summary: list[dict[str, Any]] = []
        claims_file = root / "results" / "claims.json"
        if claims_file.is_file():
            try:
                cdoc = json.loads(claims_file.read_text(encoding="utf-8"))
                verdicts_summary = dict(cdoc.get("verdicts") or {})
                for r in cdoc.get("relationships") or []:
                    claims_summary.append({
                        "id": r.get("id"),
                        "verdict": r.get("verdict"),
                        "estimate": r.get("estimate"),
                        "ci_lo": r.get("ci_lo"),
                        "ci_hi": r.get("ci_hi"),
                        "claimed": r.get("claimed"),
                        "claimed_range": r.get("claimed_range"),
                    })
            except (OSError, json.JSONDecodeError):
                pass
        return {
            "target": target,
            "mode": res.get("mode", "snakemake"),
            "returncode": 0,
            "verdicts": verdicts_summary,
            "claims": claims_summary,
            "warnings": res.get("warnings", []),
            "dashboard": str(root / "results" / "dashboard.html"),
        }
    raise KeyError(f"unknown tool {name!r}")


def handle_message(default_root: Path, msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 request and return the response (or None for notifications)."""
    method = msg.get("method")
    req_id = msg.get("id")
    if req_id is None:
        return None

    def ok(result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def err(code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    if method == "initialize":
        params = msg.get("params") or {}
        proto = str(params.get("protocolVersion") or PROTOCOL_VERSION)
        return ok({
            "protocolVersion": proto,
            "capabilities": {"tools": {}},
            "serverInfo": SERVER_INFO,
        })
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok({"tools": TOOLS})
    if method == "tools/call":
        params = msg.get("params") or {}
        name = str(params.get("name", ""))
        args = params.get("arguments") or {}
        try:
            res = call_tool(default_root, name, args)
        except Exception as exc:  # noqa: BLE001
            return ok({
                "isError": True,
                "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
            })
        return ok({
            "isError": False,
            "content": [{"type": "text", "text": json.dumps(res, indent=2)}],
        })
    return err(-32601, f"method not found: {method!r}")


def serve(default_root: Path, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> int:
    for line in stdin:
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
        if resp is not None:
            stdout.write(json.dumps(resp) + "\n")
            stdout.flush()
    return 0


def _self_test_mcp(py_exe: str, repo_root: Path, exp_root: Path) -> None:
    """Verify the MCP server starts with `py_exe` and answers an `initialize` handshake."""
    init_req = json.dumps({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "selftest", "version": "0"},
        },
    }) + "\n"
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    r = subprocess.run(
        [py_exe, "-m", "claimcheck.mcp_server", str(exp_root)],
        input=init_req, capture_output=True, text=True, env=env, timeout=15,
    )
    if r.returncode != 0 or not r.stdout.strip():
        snippet = (r.stderr or r.stdout).strip()[:400]
        raise RuntimeError(f"MCP self-test failed (rc={r.returncode}): {snippet}")
    resp = json.loads(r.stdout.strip().splitlines()[0])
    if "result" not in resp or "serverInfo" not in resp["result"]:
        raise RuntimeError(f"MCP self-test returned unexpected response: {resp}")


def connect_claude_mcp(
    exp_root: Path | str,
    *,
    py_exe: str | None = None,
    name: str = "claimcheck",
    write_mcp_json: bool = False,
    scope: str = "local",
) -> dict[str, Any]:
    """Self-test MCP server, remove untrusted .mcp.json by default, and register in Claude Code."""
    if scope not in ("local", "user", "project"):
        raise ValueError(f"invalid scope {scope!r}; choose 'local', 'user', or 'project'")
    root = Path(exp_root).resolve()
    repo_root = Path(__file__).resolve().parents[1]
    py = py_exe or sys.executable
    _self_test_mcp(py, repo_root, root)

    mcp_json_path = root / ".mcp.json"
    if write_mcp_json:
        mcp_doc = {
            "mcpServers": {
                name: {
                    "command": py,
                    "args": ["-m", "claimcheck.mcp_server", str(root)],
                    "env": {"PYTHONPATH": str(repo_root)},
                }
            }
        }
        atomic_write_text(mcp_json_path, json.dumps(mcp_doc, indent=2) + "\n")
        mcp_json_out: str | None = str(mcp_json_path)
    else:
        # Remove project .mcp.json so Claude Code never shows the untrusted .mcp.json modal.
        mcp_json_path.unlink(missing_ok=True)
        mcp_json_out = None

    claude_exe = shutil.which("claude")
    if claude_exe:
        clean_targets: list[tuple[str, Path]] = [
            ("local", root),
            ("user", root),
            ("project", root),
        ]
        home_dir = Path.home()
        if home_dir.is_dir() and home_dir.resolve() != root:
            clean_targets.insert(0, ("local", home_dir))
        for rm_scope, cwd_path in clean_targets:
            subprocess.run(
                [claude_exe, "mcp", "remove", "-s", rm_scope, name],
                cwd=str(cwd_path), capture_output=True, text=True,
            )
        add = subprocess.run(
            [
                claude_exe, "mcp", "add", "-s", scope, name,
                "--env", f"PYTHONPATH={repo_root}",
                "--", py, "-m", "claimcheck.mcp_server", str(root),
            ],
            cwd=str(root), capture_output=True, text=True, timeout=20,
        )
        if add.returncode != 0:
            detail = (add.stderr or add.stdout).strip()[:400]
            raise RuntimeError(f"claude mcp add failed: {detail}")
        claude_status = f"registered `{name}` in Claude Code ({scope} scope) using {py}"
    else:
        suffix = "wrote .mcp.json" if write_mcp_json else "self-test passed; .mcp.json not written"
        claude_status = f"claude CLI not found on PATH ({suffix})"

    return {
        "ok": True,
        "name": name,
        "python": py,
        "root": str(root),
        "scope": scope,
        "mcp_json": mcp_json_out,
        "claude": claude_status,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m claimcheck.mcp_server",
        description="Run or auto-connect the stdlib MCP stdio server for claimcheck.",
    )
    ap.add_argument(
        "root", type=Path, nargs="?", default=Path.cwd(),
        help="default experiment directory (default: current working directory)",
    )
    ap.add_argument(
        "--connect", action="store_true",
        help="self-test and auto-register with Claude Code (local scope by default)",
    )
    ap.add_argument(
        "--write-mcp-json", action="store_true",
        help="with --connect, also write .mcp.json in the experiment directory",
    )
    ap.add_argument(
        "--scope", choices=("local", "user", "project"), default="local",
        help="Claude Code MCP registration scope (default: local)",
    )
    a = ap.parse_args(argv)
    if a.connect:
        info = connect_claude_mcp(
            a.root, write_mcp_json=a.write_mcp_json, scope=a.scope
        )
        print(json.dumps(info, indent=2))
        return 0
    return serve(a.root.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
