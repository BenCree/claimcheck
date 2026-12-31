"""Research that is divided between several AI agents: is the work planned, split and checked?

From Hadfield et al., "How we built our multi-agent research system" (Anthropic, 2025),
https://www.anthropic.com/research/multi-agent-research-system.

In that system one agent leads. It plans the work and gives each part to another agent, which saves what it finds in
files. A last agent looks up the source of every statement. The checks read what such a project leaves behind:

- `context.toml`: the roles and budgets under `[research]`, the datasets and the claims
- `research/plan.md`: the plan of the agent that leads
- `research/subagents.jsonl`: one line for each part, with what the agent was told, the files it made and the number of
  tool calls it took
- `AGENTS.md`: what all agents are told
- `Snakefile` and `.snakemake/metadata`: whether a run that stopped can go on from there
- `results/claims.json` and `results/proposals.json`: the verdicts, and the questions that are still open

`python -m claimcheck.scaffold --init FOLDER` starts such a project. In a new one, the checks of the plan and the rules
pass. Those that look at finished work say `UNTESTABLE`, which never counts as a pass.
"""

from __future__ import annotations

import json
import re
import tomllib
from datetime import date, datetime
from pathlib import Path
from typing import Any, TypeGuard

from claimcheck.bestpractices import FAIL, PASS, UNTESTABLE, Check, Context, Paper, Result

PAPER = Paper(
    slug="multi_agent_research",
    title="How we built our multi-agent research system",
    authors=("Jeremy Hadfield, Barry Zhang, Kenneth Lien, Florian Scholz, Jeremy Fox, and Daniel Ford"),
    url="https://www.anthropic.com/research/multi-agent-research-system",
    year="2025",
    scope=(
        "Orchestrator-worker multi-agent research workflows: persisted external "
        "planning memory, explicit 4-field subagent delegation with disjoint wave "
        "boundaries, effort-scaling budgets, filesystem artifact handoffs, "
        "primary-source citation verification, durable checkpoints, and end-state "
        "evaluation."
    ),
)

#: What an agent has to be told about its part of the work. These are keys in `research/subagents.jsonl`.
REQUIRED_BRIEF_FIELDS = (
    "objective",
    "output_format",
    "tools_and_sources",
    "task_boundaries",
)
#: What the headings of the plan have to contain. The plan that `claimcheck.scaffold` writes has all of them.
REQUIRED_PLAN_HEADINGS = (
    "Research Question & Effort Tier",
    "Pre-Registered Lab-Book Plan",
    "Subagent Decomposition",
    "Phase Summaries & Checkpoints",
    "Citation & End-State Verification",
)

# How a claim says that it is a control, or that its answer is known: with a word between the underscores of its `id`,
# such as `CTL1_null_CONTROL`, or with a label at the start of its `evidence.source`. Capitals make no difference.
CONTROL_TOKEN_RE = re.compile(r"(?:^|_)(CONTROL|CONTROLS|DEGENERATE|SANITY)(?:_|$)")
KNOWN_ANSWER_RE = re.compile(r"(?:^|_)(KNOWN_ANSWER|KNOWNANSWER)(?:_|$)")
CONTROL_LABEL_RE = re.compile(
    r"^\s*(NEGATIVE CONTROL|POSITIVE CONTROL|RANDOM CONTROL|CONTROL|DEGENERATE)\b",
    re.IGNORECASE,
)
KNOWN_ANSWER_LABEL_RE = re.compile(r"^\s*KNOWN[ _-]?ANSWER\b", re.IGNORECASE)

#: The warnings from `claimcheck.scrutiny` that have to be sorted out before a result counts as finished.
SCRUTINY_DEFECT_CODES = frozenset({"prose_conflict", "refuted_control", "cannot_fail"})


def _nonempty_str(val: Any) -> bool:
    """Whether a value is a text that is not blank."""
    return isinstance(val, str) and bool(val.strip())


def _is_pos_int(val: Any) -> TypeGuard[int]:
    """Whether a value is a whole number above zero. To Python, True is the number 1, so that is ruled out."""
    return isinstance(val, int) and not isinstance(val, bool) and val > 0


def _is_nonneg_int(val: Any) -> TypeGuard[int]:
    """Whether a value is a whole number, zero included."""
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _safe_rel_path(root: Path, rel: str) -> Path | None:
    """The full path of `rel` in the project, or None if it leads out of the project.

    These paths come from files that agents write, so they are not trusted.
    """
    if not _nonempty_str(rel):
        return None
    p = Path(rel.strip())
    if p.is_absolute() or ".." in p.parts:
        return None
    # A link inside the project can lead out of it too, so look where the path really ends.
    root_res = root.resolve()
    resolved = (root_res / p).resolve()
    if not resolved.is_relative_to(root_res):
        return None
    return resolved


def _norm_path(raw: str) -> str:
    """A path in one spelling, so that `data/` and `./data` are the same."""
    return Path(raw.strip()).as_posix().rstrip("/")


def _paths_overlap(a: str, b: str) -> bool:
    """Whether two paths are the same, or one is a folder that holds the other."""
    pa, pb = _norm_path(a), _norm_path(b)
    if not pa or not pb:
        return False
    return pa == pb or pa.startswith(pb + "/") or pb.startswith(pa + "/")


def _load_context(ctx: Context) -> tuple[dict[str, Any] | None, str | None]:
    """What `context.toml` says, and what is wrong with it. Without such a file both are None."""
    p = ctx.root / "context.toml"
    if not p.is_file():
        return None, None
    try:
        return tomllib.loads(p.read_text(encoding="utf-8")), None
    except (OSError, tomllib.TOMLDecodeError) as exc:
        return None, f"context.toml could not be parsed: {exc}"


def _context_or_result(ctx: Context) -> dict[str, Any] | Result:
    """What `context.toml` says, or what a check answers if it cannot read that file."""
    doc, err = _load_context(ctx)
    if err:
        return Result(FAIL, err, evidence="context.toml")
    if doc is None:
        return Result(UNTESTABLE, "no context.toml in project root", evidence="context.toml")
    return doc


def _first_six(problems: list[str]) -> str:
    """The first six problems in one line. All of them could fill a page."""
    return "; ".join(problems[:6])


def _subtable(parent: dict[str, Any], name: str) -> dict[str, Any]:
    """The table `name` inside another one, or an empty one if there is none."""
    inner = parent.get(name)
    return inner if isinstance(inner, dict) else {}


def _research_table(doc: dict[str, Any]) -> dict[str, Any]:
    """The `[research]` table of `context.toml`, or an empty one."""
    return _subtable(doc, "research")


def applies(ctx: Context) -> bool:
    """Whether the project divides its work between AI agents: its `context.toml` then has a `[research]` table."""
    doc, _ = _load_context(ctx)
    return bool(_research_table(doc or {}))


def _load_subagent_log(ctx: Context, doc: dict[str, Any]) -> tuple[list[dict[str, Any]] | None, str | None, str]:
    """The records in the log of the agents, what is wrong with the log, and where it is.

    If one line cannot be read there are no records at all, because a check of the rest would look complete.
    """
    r = _research_table(doc)
    rel = str(r.get("subagent_log") or "research/subagents.jsonl")
    log_path = _safe_rel_path(ctx.root, rel)
    if log_path is None:
        return None, f"subagent_log path {rel!r} escapes project root or is invalid", rel
    if not log_path.is_file():
        return None, f"subagent log {rel} does not exist", rel
    records: list[dict[str, Any]] = []
    try:
        lines = log_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return None, f"could not read {rel}: {exc}", rel
    for lineno, line in enumerate(lines, 1):
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError as exc:
            return None, f"{rel}:{lineno}: invalid JSON ({exc})", rel
        if not isinstance(obj, dict):
            return None, f"{rel}:{lineno}: expected JSON object, got {type(obj).__name__}", rel
        records.append(obj)
    return records, None, rel


def _load_claims_json(ctx: Context, doc: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """The file with the verdicts, or None if it is missing or cannot be read, and where it should be."""
    r = _research_table(doc)
    rel = str(r.get("citation_gate") or "results/claims.json")
    p = _safe_rel_path(ctx.root, rel)
    if p is None or not p.is_file():
        return None, rel
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, rel
    return (data if isinstance(data, dict) else None), rel


# ------------------------------------------------------------------------ must


def _orchestrator_roles_declared(ctx: Context) -> Result:
    """One agent leads, others do the parts, one looks after the sources, and each knows what it does not decide."""
    doc = _context_or_result(ctx)
    if isinstance(doc, Result):
        return doc
    r = doc.get("research")
    if not isinstance(r, dict):
        return Result(
            FAIL,
            "context.toml has no [research] table declaring the orchestrator-worker schema; "
            "run `python -m claimcheck.scaffold --init <dir>` to initialise it",
            evidence="context.toml",
        )
    issues: list[str] = []
    if r.get("pattern") != "orchestrator-worker":
        issues.append(f"pattern={r.get('pattern')!r} (expected 'orchestrator-worker')")
    # Each role has to say what it decides, and what it leaves to others.
    roles = r.get("roles")
    if not isinstance(roles, dict):
        issues.append("missing [research.roles]")
    else:
        for role_name in ("lead_researcher", "subagent", "citation_agent"):
            rt = roles.get(role_name)
            if not isinstance(rt, dict):
                issues.append(f"missing [research.roles.{role_name}]")
                continue
            if not _nonempty_str(rt.get("decides")):
                issues.append(f"{role_name}.decides is empty")
            if not _nonempty_str(rt.get("never_decides")):
                issues.append(f"{role_name}.never_decides is empty")
        # An agent that does a part has to be told enough about it, and hands over files.
        sub = roles.get("subagent")
        if isinstance(sub, dict):
            rbf = sub.get("required_brief_fields")
            if not isinstance(rbf, list):
                issues.append("subagent.required_brief_fields missing")
            else:
                missing_f = sorted(set(REQUIRED_BRIEF_FIELDS) - set(rbf))
                if missing_f:
                    issues.append(f"subagent.required_brief_fields missing {missing_f}")
            if sub.get("handoff") != "filesystem":
                issues.append(f"subagent.handoff={sub.get('handoff')!r} (expected 'filesystem')")
    if issues:
        return Result(FAIL, "; ".join(issues), evidence="context.toml [research]")
    return Result(
        PASS,
        "orchestrator-worker pattern, all 3 roles (lead_researcher, subagent, citation_agent), "
        "4 required brief fields, and filesystem handoff are declared",
        evidence="context.toml [research.roles]",
    )


def _persisted_memory_plan(ctx: Context) -> Result:
    """The plan is in a file, because a long run can outgrow what an agent keeps in its context window."""
    doc = _context_or_result(ctx)
    if isinstance(doc, Result):
        return doc
    rel = str(_research_table(doc).get("memory") or "research/plan.md")
    plan_path = _safe_rel_path(ctx.root, rel)
    if plan_path is None:
        return Result(FAIL, f"[research].memory path {rel!r} escapes project root", evidence=rel)
    if not plan_path.is_file():
        return Result(
            FAIL,
            f"persisted external memory file {rel} is missing",
            evidence=rel,
        )
    # Only the headings are checked. Whether the text below them makes sense is for a person to say.
    text = plan_path.read_text(encoding="utf-8", errors="replace")
    headings = [ln.lstrip("#").strip() for ln in text.splitlines() if re.match(r"^#{1,3}\s+", ln)]
    missing = [req for req in REQUIRED_PLAN_HEADINGS if not any(req.lower() in h.lower() for h in headings)]
    if missing:
        return Result(
            FAIL,
            f"{rel} is missing required external-memory section(s): {', '.join(missing)}",
            evidence=f"{rel} ({len(headings)} heading(s))",
        )
    return Result(
        PASS,
        f"{rel} persists all {len(REQUIRED_PLAN_HEADINGS)} required planning and checkpoint "
        "sections outside the live context window",
        evidence=rel,
    )


def _effort_scaling_declared(ctx: Context) -> Result:
    """The project says how many agents and tool calls a question may take, and a simple one takes few.

    `claimcheck.scaffold` writes numbers that pass. For the tool calls, the limits here leave some room above them.
    """
    doc = _context_or_result(ctx)
    if isinstance(doc, Result):
        return doc
    r = _research_table(doc)
    es = r.get("effort_scaling")
    if not isinstance(es, dict):
        return Result(
            FAIL,
            "context.toml is missing [research.effort_scaling] budgets",
            evidence="context.toml",
        )
    max_par = r.get("max_parallel_subagents")
    issues: list[str] = []
    if not _is_pos_int(max_par):
        issues.append(f"research.max_parallel_subagents={max_par!r} must be a positive int")

    # A simple question is for one agent, with at most 15 tool calls.
    simple = es.get("simple")
    if not isinstance(simple, dict):
        issues.append("missing [research.effort_scaling.simple]")
    else:
        if simple.get("max_agents") != 1 or isinstance(simple.get("max_agents"), bool):
            issues.append(f"simple.max_agents={simple.get('max_agents')!r} (expected 1)")
        lo, hi = simple.get("min_tool_calls"), simple.get("max_tool_calls")
        if not (_is_pos_int(lo) and _is_pos_int(hi) and 1 <= lo <= hi <= 15):
            issues.append(f"simple tool budget [{lo!r}, {hi!r}] must satisfy 1 <= min <= max <= 15")

    # A comparison is for two to four agents, with at most 20 tool calls each.
    comp = es.get("comparison")
    if not isinstance(comp, dict):
        issues.append("missing [research.effort_scaling.comparison]")
    else:
        sa_lo, sa_hi = comp.get("min_subagents"), comp.get("max_subagents")
        if not (_is_pos_int(sa_lo) and _is_pos_int(sa_hi) and 2 <= sa_lo <= sa_hi <= 4):
            issues.append(f"comparison subagents [{sa_lo!r}, {sa_hi!r}] must satisfy 2 <= min <= max <= 4")
        tc_lo = comp.get("min_tool_calls_per_subagent")
        tc_hi = comp.get("max_tool_calls_per_subagent")
        if not (_is_pos_int(tc_lo) and _is_pos_int(tc_hi) and 1 <= tc_lo <= tc_hi <= 20):
            issues.append(f"comparison tool budget [{tc_lo!r}, {tc_hi!r}] must satisfy 1 <= min <= max <= 20")

    # A complex question is for five agents or more. They start in waves, and a wave cannot be larger than the number
    # of agents that may work at the same time.
    cplx = es.get("complex")
    if not isinstance(cplx, dict):
        issues.append("missing [research.effort_scaling.complex]")
    else:
        sa_lo, sa_hi = cplx.get("min_subagents"), cplx.get("max_subagents")
        if not (_is_pos_int(sa_lo) and _is_pos_int(sa_hi) and 5 <= sa_lo <= sa_hi):
            issues.append(f"complex subagents [{sa_lo!r}, {sa_hi!r}] must satisfy 5 <= min <= max")
        ws = cplx.get("wave_size")
        if not (_is_pos_int(ws) and _is_pos_int(max_par) and 1 <= ws <= max_par):
            issues.append(
                f"complex.wave_size={ws!r} must satisfy 1 <= wave_size <= max_parallel_subagents ({max_par!r})"
            )
        tc_lo = cplx.get("min_tool_calls_per_subagent")
        tc_hi = cplx.get("max_tool_calls_per_subagent")
        if not (_is_pos_int(tc_lo) and _is_pos_int(tc_hi) and 1 <= tc_lo <= tc_hi):
            issues.append(f"complex tool budget [{tc_lo!r}, {tc_hi!r}] must satisfy 1 <= min <= max")

    if issues:
        return Result(FAIL, "; ".join(issues), evidence="context.toml [research.effort_scaling]")
    return Result(
        PASS,
        "simple, comparison, and complex effort-scaling budgets are declared with valid bounds",
        evidence="context.toml [research.effort_scaling]",
    )


def _subagent_briefs_complete(ctx: Context) -> Result:
    """Every agent was told what to find out, in which form to hand it over, with which tools, and where to stop."""
    doc = _context_or_result(ctx)
    if isinstance(doc, Result):
        return doc
    records, log_err, rel = _load_subagent_log(ctx, doc)
    if log_err is not None or records is None:
        return Result(FAIL, log_err or "subagent log unreadable", evidence=rel)
    if not records:
        return Result(
            UNTESTABLE,
            f"{rel} has 0 subagent records; log delegations with `claimcheck_log_subagent`",
            evidence=rel,
        )
    bad: list[str] = []
    for idx, rec in enumerate(records):
        sid = str(rec.get("id") or f"record[{idx}]")
        if not _nonempty_str(rec.get("id")):
            bad.append(f"{sid}: missing id")
        # 15 characters is a choice made here. Anything shorter is a word or two, such as "find papers".
        obj = rec.get("objective")
        if not isinstance(obj, str) or len(obj.strip()) < 15:
            bad.append(f"{sid}: objective missing or < 15 chars")
        if not _nonempty_str(rec.get("output_format")):
            bad.append(f"{sid}: missing output_format")
        ts = rec.get("tools_and_sources")
        if not isinstance(ts, list) or not ts or not all(_nonempty_str(x) for x in ts):
            bad.append(f"{sid}: tools_and_sources must be a non-empty list of strings")
        tb = rec.get("task_boundaries")
        if not isinstance(tb, dict):
            bad.append(f"{sid}: missing task_boundaries object")
        else:
            op = tb.get("owned_paths")
            if not isinstance(op, list) or not all(_nonempty_str(x) for x in op):
                bad.append(f"{sid}: task_boundaries.owned_paths must be a list of strings")
            if not _is_pos_int(tb.get("max_tool_calls")):
                bad.append(f"{sid}: task_boundaries.max_tool_calls must be a positive int")
    if bad:
        return Result(FAIL, _first_six(bad), evidence=f"{rel} ({len(records)} record(s))")
    return Result(
        PASS,
        f"all {len(records)} logged subagent brief(s) declare id, objective, output_format, "
        "tools_and_sources, and task_boundaries",
        evidence=f"{rel} ({len(records)} record(s))",
    )


def _parallel_wave_boundaries_disjoint(ctx: Context) -> Result:
    """Agents that work at the same time do not write to the same files."""
    doc = _context_or_result(ctx)
    if isinstance(doc, Result):
        return doc
    records, log_err, rel = _load_subagent_log(ctx, doc)
    if log_err is not None or records is None:
        return Result(FAIL, log_err or "subagent log unreadable", evidence=rel)
    if not records:
        return Result(UNTESTABLE, f"{rel} has 0 subagent records", evidence=rel)

    # First each agent by itself: it cannot own a path that it is also told to stay away from. On the way, collect who
    # works in which wave.
    conflicts: list[str] = []
    by_wave: dict[Any, list[tuple[str, list[str]]]] = {}
    for idx, rec in enumerate(records):
        sid = str(rec.get("id") or f"record[{idx}]")
        tb = rec.get("task_boundaries")
        if not isinstance(tb, dict):
            continue
        owned = [p for p in (tb.get("owned_paths") or []) if _nonempty_str(p)]
        excl = [p for p in (tb.get("excluded_paths") or []) if _nonempty_str(p)]
        for op in owned:
            for ep in excl:
                if _paths_overlap(op, ep):
                    conflicts.append(f"{sid}: owned {op!r} overlaps own excluded {ep!r}")
        by_wave.setdefault(rec.get("wave", 1), []).append((sid, owned))

    # Then the agents of each wave, two at a time. An agent that is alone in its wave has nobody to get in the way of.
    parallel_waves = 0
    for wave, members in sorted(by_wave.items(), key=lambda kv: str(kv[0])):
        if len(members) < 2:
            continue
        parallel_waves += 1
        for i in range(len(members)):
            sid_a, owned_a = members[i]
            for j in range(i + 1, len(members)):
                sid_b, owned_b = members[j]
                for pa in owned_a:
                    for pb in owned_b:
                        if _paths_overlap(pa, pb):
                            conflicts.append(f"wave {wave}: {sid_a} ({pa!r}) overlaps {sid_b} ({pb!r})")

    if conflicts:
        return Result(FAIL, _first_six(conflicts), evidence=rel)
    if parallel_waves == 0:
        return Result(
            UNTESTABLE,
            f"{rel} has no parallel wave (>= 2 subagents) to verify disjoint ownership",
            evidence=f"{rel} ({len(records)} record(s))",
        )
    return Result(
        PASS,
        f"all {parallel_waves} parallel wave(s) have strictly disjoint owned_paths and zero self-overlaps",
        evidence=f"{rel} ({len(records)} record(s))",
    )


def _filesystem_artifact_handoffs(ctx: Context) -> Result:
    """An agent hands over files. If it only tells the next one what it found, a bit is lost each time."""
    doc = _context_or_result(ctx)
    if isinstance(doc, Result):
        return doc
    r = _research_table(doc)
    roles = _subtable(r, "roles")
    sub = _subtable(roles, "subagent")
    if sub.get("handoff") != "filesystem":
        return Result(
            FAIL,
            f"research.roles.subagent.handoff={sub.get('handoff')!r} (expected 'filesystem')",
            evidence="context.toml [research.roles.subagent]",
        )
    records, log_err, rel = _load_subagent_log(ctx, doc)
    if log_err is not None or records is None:
        return Result(FAIL, log_err or "subagent log unreadable", evidence=rel)
    # Only agents that are done and were meant to write something can have left files.
    writers = [rec for rec in records if rec.get("status") == "completed" and not bool(rec.get("read_only", False))]
    if not writers:
        return Result(
            UNTESTABLE,
            f"handoff='filesystem' declared, but {rel} has 0 completed non-read-only subagents",
            evidence=rel,
        )
    bad: list[str] = []
    verified = 0
    for rec in writers:
        sid = str(rec.get("id") or "?")
        arts = rec.get("artifact_paths")
        if not isinstance(arts, list) or not arts or not all(_nonempty_str(a) for a in arts):
            bad.append(f"{sid}: completed writer declares no artifact_paths")
            continue
        for art in arts:
            ap = _safe_rel_path(ctx.root, art)
            if ap is None:
                bad.append(f"{sid}: artifact path {art!r} escapes project root")
            elif not ap.is_file():
                bad.append(f"{sid}: artifact {art!r} does not exist on disk")
            elif ap.stat().st_size == 0:
                bad.append(f"{sid}: artifact {art!r} is empty (0 bytes)")
            else:
                verified += 1
    if bad:
        return Result(FAIL, _first_six(bad), evidence=rel)
    return Result(
        PASS,
        f"{verified} artifact file(s) across {len(writers)} completed writer subagent(s) "
        "verified directly on the filesystem",
        evidence=rel,
    )


def _claims_and_manual_datasets_attributed(ctx: Context) -> Result:
    """Every claim says where it comes from, and so does every dataset that a person put there."""
    doc = _context_or_result(ctx)
    if isinstance(doc, Result):
        return doc
    rels = [r for r in (doc.get("relationships") or []) if isinstance(r, dict)]
    manuals = [d for d in (doc.get("datasets") or []) if isinstance(d, dict) and d.get("origin") == "manual"]
    if not rels and not manuals:
        return Result(
            UNTESTABLE,
            "0 relationships and 0 manual datasets declared yet",
            evidence="context.toml",
        )
    # The source of a claim, and where in it to look.
    missing: list[str] = []
    for idx, rel in enumerate(rels):
        cid = str(rel.get("id") or f"relationships[{idx}]")
        ev = rel.get("evidence")
        if not isinstance(ev, dict):
            missing.append(f"{cid}: missing [relationships.evidence]")
            continue
        if not _nonempty_str(ev.get("source")):
            missing.append(f"{cid}: missing evidence.source")
        if not _nonempty_str(ev.get("locator")):
            missing.append(f"{cid}: missing evidence.locator")
    # The same three things that `datasets.load` wants from a manual dataset.
    for idx, ds in enumerate(manuals):
        did = str(ds.get("id") or f"datasets[{idx}]")
        if not _nonempty_str(ds.get("source")):
            missing.append(f"dataset {did}: missing source")
        ret = ds.get("retrieved")
        if not (isinstance(ret, (date, datetime)) or _nonempty_str(ret)):
            missing.append(f"dataset {did}: missing retrieved date")
        if not _nonempty_str(ds.get("sha256")):
            missing.append(f"dataset {did}: missing sha256")
    if missing:
        return Result(FAIL, _first_six(missing), evidence="context.toml")
    return Result(
        PASS,
        f"all {len(rels)} claim(s) carry evidence source+locator and all "
        f"{len(manuals)} manual dataset(s) carry source, retrieved, and sha256",
        evidence="context.toml",
    )


# ---------------------------------------------------------------------- should


def _effort_budgets_respected(ctx: Context) -> Result:
    """The agents stayed within the budgets of the project, and each one within the limit that it was given."""
    doc = _context_or_result(ctx)
    if isinstance(doc, Result):
        return doc
    records, log_err, rel = _load_subagent_log(ctx, doc)
    if log_err is not None or records is None:
        return Result(FAIL, log_err or "subagent log unreadable", evidence=rel)
    if not records:
        return Result(UNTESTABLE, f"{rel} has 0 subagent records", evidence=rel)

    r = _research_table(doc)
    es = _subtable(r, "effort_scaling")
    max_par = r.get("max_parallel_subagents", 5)
    issues: list[str] = []
    by_wave: dict[Any, list[dict[str, Any]]] = {}

    # First the tool calls of each agent, against its own limit and against the one for this kind of question.
    for idx, rec in enumerate(records):
        sid = str(rec.get("id") or f"record[{idx}]")
        tier = rec.get("effort_tier")
        if tier not in ("simple", "comparison", "complex"):
            issues.append(f"{sid}: invalid effort_tier {tier!r}")
            continue
        by_wave.setdefault(rec.get("wave", 1), []).append(rec)
        tc = rec.get("tool_calls", 0)
        if not _is_nonneg_int(tc):
            issues.append(f"{sid}: tool_calls={tc!r} must be a non-negative int")
            continue
        tb = _subtable(rec, "task_boundaries")
        declared_cap = tb.get("max_tool_calls")
        if _is_pos_int(declared_cap) and tc > declared_cap:
            issues.append(f"{sid}: tool_calls {tc} exceeds brief max_tool_calls {declared_cap}")
        tcfg = _subtable(es, tier)
        tier_cap = tcfg.get("max_tool_calls") if tier == "simple" else tcfg.get("max_tool_calls_per_subagent")
        if _is_pos_int(tier_cap) and tc > tier_cap:
            issues.append(f"{sid}: tool_calls {tc} exceeds {tier} tier budget {tier_cap}")

    # Then the number of agents in each wave.
    for wave, members in sorted(by_wave.items(), key=lambda kv: str(kv[0])):
        tiers = {m.get("effort_tier") for m in members}
        if _is_pos_int(max_par) and len(members) > max_par:
            issues.append(f"wave {wave}: {len(members)} subagents > max_parallel_subagents {max_par}")
        if "simple" in tiers and len(members) > 1:
            issues.append(f"wave {wave}: simple tier spawned {len(members)} subagents (limit 1)")
        comp_max = _subtable(es, "comparison").get("max_subagents")
        if tiers == {"comparison"} and _is_pos_int(comp_max) and len(members) > comp_max:
            issues.append(f"wave {wave}: comparison tier spawned {len(members)} subagents (limit {comp_max})")

    if issues:
        return Result(FAIL, _first_six(issues), evidence=rel)
    return Result(
        PASS,
        f"all {len(records)} subagent record(s) across {len(by_wave)} wave(s) stay within "
        "effort-scaling and parallelism budgets",
        evidence=rel,
    )


def _agents_md_heuristics(ctx: Context) -> Result:
    """`AGENTS.md` says how the agents should pick tools, search, think, share the work, and write claims down first.

    This only looks for a few words. A pass means that the subjects come up, not that the advice is good.
    """
    text = ctx.read("AGENTS.md")
    if not text.strip():
        return Result(
            FAIL,
            "AGENTS.md is missing; run `python -m claimcheck.scaffold --init <dir>` to create it",
            evidence="AGENTS.md",
        )
    lower = text.lower()
    checks = (
        (
            "tool/schema inspection",
            "claimcheck_get_schema" in lower or "inspect available tools" in lower,
        ),
        (
            "broad-to-narrow search",
            "start wide" in lower and "narrow" in lower,
        ),
        (
            "extended and interleaved thinking",
            "extended thinking" in lower and "interleaved thinking" in lower,
        ),
        ("parallel execution", "parallel" in lower),
        (
            "pre-registration / claimcheck referee",
            "pre-register" in lower and "claimcheck" in lower,
        ),
    )
    missing = [label for label, ok in checks if not ok]
    if missing:
        return Result(
            FAIL,
            f"AGENTS.md omits required research heuristic(s): {', '.join(missing)}",
            evidence="AGENTS.md",
        )
    return Result(
        PASS,
        "AGENTS.md encodes tool inspection, broad-to-narrow search, extended/interleaved "
        "thinking, parallel execution, and pre-registered claimcheck adjudication",
        evidence="AGENTS.md",
    )


def _is_marked(claim: dict[str, Any], word_in_id: re.Pattern[str], label: re.Pattern[str]) -> bool:
    """Whether a claim says, in its `id` or at the start of its source, that it is of a certain kind."""
    evidence = claim.get("evidence")
    source = str(evidence.get("source") or "") if isinstance(evidence, dict) else ""
    return bool(word_in_id.search(str(claim.get("id") or "").upper()) or label.search(source))


def _end_state_evaluation_gate(ctx: Context) -> Result:
    """The work is judged by its result, with a control and a claim whose answer is known among the claims.

    Without those two, nobody can say whether the method would have noticed a wrong claim.
    """
    doc = _context_or_result(ctx)
    if isinstance(doc, Result):
        return doc
    rels = [r for r in (doc.get("relationships") or []) if isinstance(r, dict)]
    claims, rel_path = _load_claims_json(ctx, doc)
    if not rels or claims is None:
        return Result(
            UNTESTABLE,
            f"requires registered relationships and adjudicated {rel_path}",
            evidence=rel_path,
        )

    issues: list[str] = []
    if not any(_is_marked(r, CONTROL_TOKEN_RE, CONTROL_LABEL_RE) for r in rels):
        issues.append("missing a CONTROL claim (id token _CONTROL or evidence.source label)")
    if not any(_is_marked(r, KNOWN_ANSWER_RE, KNOWN_ANSWER_LABEL_RE) for r in rels):
        issues.append("missing a KNOWN_ANSWER claim (id token _KNOWN_ANSWER or evidence.source label)")
    # A claim with a mistake in it could not be judged.
    spec_errs = int(claims.get("n_spec_errors") or 0)
    if spec_errs != 0:
        issues.append(f"{rel_path} reports n_spec_errors={spec_errs}")
    warnings = claims.get("warnings") or []
    defect_warnings = [w for w in warnings if isinstance(w, dict) and w.get("code") in SCRUTINY_DEFECT_CODES]
    if defect_warnings:
        codes = ", ".join(sorted({str(w.get("code")) for w in defect_warnings}))
        issues.append(f"{len(defect_warnings)} scrutiny defect warning(s) ({codes})")
    if issues:
        return Result(FAIL, "; ".join(issues), evidence=rel_path)
    return Result(
        PASS,
        f"end-state gate passed: CONTROL and KNOWN_ANSWER present, 0 spec errors, 0 scrutiny defects in {rel_path}",
        evidence=rel_path,
    )


def _durable_checkpoints(ctx: Context) -> Result:
    """The project runs with the shared Snakemake rules, so a run that stopped goes on from what is finished."""
    snake = ctx.read("Snakefile")
    if not snake.strip():
        return Result(FAIL, "Snakefile is missing", evidence="Snakefile")
    if "claimcheck.workflow" not in snake or "RULES" not in snake:
        return Result(
            FAIL,
            "Snakefile does not include shared `claimcheck.workflow.RULES`",
            evidence="Snakefile",
        )
    # Snakemake writes a record of every file that it makes. If there are verdicts and no records, the verdicts were
    # made without it, or they came with a copy of the project that lacks the records, such as a fresh clone.
    doc, _ = _load_context(ctx)
    claims_rel = str(_research_table(doc or {}).get("citation_gate") or "results/claims.json")
    claims_path = _safe_rel_path(ctx.root, claims_rel)
    if claims_path is not None and claims_path.is_file():
        meta_dir = ctx.root / ".snakemake" / "metadata"
        files = [p for p in meta_dir.rglob("*") if p.is_file()] if meta_dir.is_dir() else []
        if not files:
            return Result(
                FAIL,
                f"{claims_rel} exists without durable .snakemake/metadata checkpoints; "
                "run `snakemake -c1` instead of bypassing the workflow",
                evidence=".snakemake/metadata",
            )
        return Result(
            PASS,
            f"Snakefile includes claimcheck.workflow.RULES and {len(files)} .snakemake/metadata checkpoint(s) exist",
            evidence=".snakemake/metadata",
        )
    return Result(
        PASS,
        "Snakefile includes shared claimcheck.workflow.RULES for durable resume checkpoints "
        "(no results/claims.json built yet)",
        evidence="Snakefile",
    )


# -------------------------------------------------------------------- consider


def _primary_sources_and_human_review(ctx: Context) -> Result:
    """The agents are told to prefer original sources, and a person gets a list of what did not come out as claimed."""
    doc = _context_or_result(ctx)
    if isinstance(doc, Result):
        return doc
    issues: list[str] = []
    if _research_table(doc).get("primary_sources_only") is not True:
        issues.append("[research].primary_sources_only is not set to true")
    agents_text = ctx.read("AGENTS.md").lower()
    if "primary source" not in agents_text:
        issues.append("AGENTS.md does not instruct preference for primary sources")

    # `claimcheck.propose` writes that list.
    claims, rel_path = _load_claims_json(ctx, doc)
    if claims is not None:
        verdicts = claims.get("verdicts") or {}
        needs_review = int(verdicts.get("refuted") or 0) + int(verdicts.get("unverifiable") or 0)
        if needs_review > 0 and not (ctx.root / "results" / "proposals.json").is_file():
            issues.append(
                f"{rel_path} has {needs_review} refuted/unverifiable claim(s) "
                "but results/proposals.json is missing for human review"
            )
    if issues:
        return Result(FAIL, "; ".join(issues), evidence="context.toml / AGENTS.md / results/")
    return Result(
        PASS,
        "primary-source preference is declared and human-review escalation artifacts are in place",
        evidence="context.toml [research] + AGENTS.md",
    )


CHECKS = [
    # must
    Check(
        id="mar-01",
        severity="must",
        section="§02 Architecture overview for Research",
        question=(
            "Does context.toml declare the orchestrator-worker pattern, all 3 roles "
            "(lead_researcher, subagent, citation_agent), 4 brief fields, and filesystem handoff?"
        ),
        measures="context.toml [research] and [research.roles.*]",
        fn=_orchestrator_roles_declared,
    ),
    Check(
        id="mar-02",
        severity="must",
        section="§02 Architecture overview; §07 Appendix — Long-horizon conversation management",
        question=(
            "Does a persisted external memory file hold the plan, pre-registered lab-book entry, "
            "subagent decomposition, phase checkpoints, and citation checklist?"
        ),
        measures="research/plan.md headings",
        fn=_persisted_memory_plan,
    ),
    Check(
        id="mar-03",
        severity="must",
        section="§03 Scale effort to query complexity; §01 Token economics",
        question=("Are explicit effort-scaling budgets declared for simple, comparison, and complex research tiers?"),
        measures="context.toml [research.effort_scaling.*] and max_parallel_subagents",
        fn=_effort_scaling_declared,
    ),
    Check(
        id="mar-04",
        severity="must",
        section="§03 Prompt engineering — Teach the orchestrator how to delegate",
        question=(
            "Does every logged subagent brief specify objective, output_format, "
            "tools_and_sources, and task_boundaries?"
        ),
        measures="research/subagents.jsonl records",
        fn=_subagent_briefs_complete,
    ),
    Check(
        id="mar-05",
        severity="must",
        section="§03 Teach the orchestrator how to delegate; §05 Production reliability",
        question=(
            "Are parallel subagent waves strictly disjoint in owned_paths with zero owned/excluded self-overlaps?"
        ),
        measures="task_boundaries path pairs per wave in research/subagents.jsonl",
        fn=_parallel_wave_boundaries_disjoint,
    ),
    Check(
        id="mar-06",
        severity="must",
        section="§07 Appendix — Subagent output to a filesystem",
        question=(
            "Do completed writer subagents persist non-empty artifacts directly to the filesystem "
            "to avoid the 'game of telephone'?"
        ),
        measures="artifact_paths existence and size for completed writers in subagents.jsonl",
        fn=_filesystem_artifact_handoffs,
    ),
    Check(
        id="mar-07",
        severity="must",
        section="§02 CitationAgent; §04 Effective evaluation of agents",
        question=(
            "Is every registered claim attributed (evidence.source + locator) and every manual "
            "dataset pinned (source, retrieved, sha256)?"
        ),
        measures="[[relationships]].evidence and manual [[datasets]] in context.toml",
        fn=_claims_and_manual_datasets_attributed,
    ),
    # should
    Check(
        id="mar-08",
        severity="should",
        section="§03 Scale effort to query complexity; §03 Parallel tool calling",
        question=(
            "Do logged subagent wave sizes and tool-call counts respect their declared "
            "effort tier and parallelism cap?"
        ),
        measures="tool_calls and wave counts in research/subagents.jsonl",
        fn=_effort_budgets_respected,
    ),
    Check(
        id="mar-09",
        severity="should",
        section=(
            "§03 Tool design and selection; Start wide, then narrow down; "
            "Guide the thinking process; Parallel tool calling"
        ),
        question=(
            "Does AGENTS.md instruct tool inspection first, broad-to-narrow search, "
            "extended/interleaved thinking, parallel execution, and pre-registration?"
        ),
        measures="AGENTS.md sections and heuristics",
        fn=_agents_md_heuristics,
    ),
    Check(
        id="mar-10",
        severity="should",
        section="§04 Effective evaluation of agents; §07 Appendix — End-state evaluation",
        question=(
            "Does the end-state verdict bundle include CONTROL and KNOWN_ANSWER claims, "
            "0 spec errors, and 0 scrutiny defects?"
        ),
        measures="context.toml relationships and results/claims.json",
        fn=_end_state_evaluation_gate,
    ),
    Check(
        id="mar-11",
        severity="should",
        section="§05 Production reliability — Agents are stateful and errors compound",
        question=(
            "Does the project use shared claimcheck.workflow rules and durable .snakemake/metadata checkpoints?"
        ),
        measures="Snakefile and .snakemake/metadata/",
        fn=_durable_checkpoints,
    ),
    # consider
    Check(
        id="mar-12",
        severity="consider",
        section="§04 Human evaluation catches what automation misses",
        question=(
            "Are primary-source preference and human-review escalation (results/proposals.json "
            "when claims are refuted/unverifiable) in place?"
        ),
        measures="context.toml [research].primary_sources_only, AGENTS.md, results/proposals.json",
        fn=_primary_sources_and_human_review,
    ),
]
