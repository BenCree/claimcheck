"""Extract open scientific questions from verdicts/beliefs and propose follow-up experiments.

    # Extract open questions into results/proposals.json and results/proposals.md (no LLM needed)
    python -m claimcheck.propose <experiment-dir>

    # Ask your linked LLM backend to propose an experiment for each unanswered question
    CLAIMCHECK_LLM_URL=http://localhost:11434/v1 CLAIMCHECK_LLM_MODEL=llama3.2 \\
        python -m claimcheck.propose <experiment-dir> --llm

    # Or with Gemini / OpenAI / Anthropic via environment key:
    GEMINI_API_KEY=... python -m claimcheck.propose <experiment-dir> --llm
    OPENAI_API_KEY=... python -m claimcheck.propose <experiment-dir> --llm
    ANTHROPIC_API_KEY=... python -m claimcheck.propose <experiment-dir> --llm

    # Write an answer directly beside a question (also called by claimcheck.mcp_server)
    python -m claimcheck.propose <experiment-dir> --answer Q1_... \\
        --experiment "Increase cohort from 6 to 60 sessions" \\
        --claim-toml '[[relationships]] ...' --cost "10 s CPU" --by "operator"

Pure standard library: no SDK dependency is required to link OpenAI-compatible,
Gemini, Anthropic, or local Ollama endpoints.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import tomllib
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from claimcheck._io import atomic_write_text

_CONTROL_RE = re.compile(r"(?:^|_)(?:CONTROL|KNOWN_ANSWER|BASELINE|DEGENERATE)(?:$|_)", re.I)
_FELT_RE = re.compile(r"(?:^|[^a-z0-9])felt(?:$|[^a-z0-9])", re.I)
_GLASS_RE = re.compile(r"(?:^|[^a-z0-9])glass(?:$|[^a-z0-9])", re.I)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", text).strip("_")[:64] or "item"


def _detect_multi_surface(
    root: Path, rels: list[dict[str, Any]]
) -> tuple[bool, list[str], list[str]]:
    """Return (has_multi_surface, surfaces_found, missing_methods) for surface/protocol traps."""
    ctx_path = root / "context.toml"
    ctx: dict[str, Any] = {}
    if ctx_path.is_file():
        try:
            ctx = tomllib.loads(ctx_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
            ctx = {}

    datasets = [d for d in (ctx.get("datasets") or []) if isinstance(d, dict)]
    ctx_rels = [r for r in (ctx.get("relationships") or []) if isinstance(r, dict)]
    all_rels = [*rels, *ctx_rels]

    tokens: list[str] = []
    surfaces_found: set[str] = set()

    for d in datasets:
        did = str(d.get("id", ""))
        tokens.append(did)
        for rel_file in d.get("files") or []:
            fstr = str(rel_file)
            tokens.append(fstr)
            p = root / fstr
            if not p.is_file() or p.stat().st_size == 0:
                continue
            try:
                with p.open(newline="", encoding="utf-8-sig") as fh:
                    reader = csv.DictReader(fh)
                    if reader.fieldnames and "surface" in reader.fieldnames:
                        for idx, row in enumerate(reader):
                            if idx >= 5000:
                                break
                            sval = (row.get("surface") or "").strip()
                            if sval:
                                surfaces_found.add(sval)
            except (OSError, UnicodeDecodeError, csv.Error):
                continue

    for r in all_rels:
        for k in ("id", "x", "y"):
            if r.get(k):
                tokens.append(str(r[k]))

    joined_tokens = " ".join(tokens)
    if _FELT_RE.search(joined_tokens):
        surfaces_found.add("felt")
    if _GLASS_RE.search(joined_tokens):
        surfaces_found.add("glass")

    if len(surfaces_found) < 2:
        return False, sorted(surfaces_found), []

    has_pool_check = any(str(r.get("method", "")) == "pool_check" for r in all_rels)
    has_mean_diff = any(str(r.get("method", "")) == "mean_diff" for r in all_rels)
    missing = [
        m for m, present in (("pool_check", has_pool_check), ("mean_diff", has_mean_diff))
        if not present
    ]
    return bool(missing), sorted(surfaces_found), missing


def extract_questions(root: Path | str) -> list[dict[str, Any]]:
    """Deterministically list every open question implied by claims.json and belief.json."""
    root = Path(root).resolve()
    claims_path = root / "results" / "claims.json"
    if not claims_path.is_file():
        raise FileNotFoundError(
            f"no verdicts file at {claims_path}; run `claimcheck.relate` first"
        )
    claims = json.loads(claims_path.read_text(encoding="utf-8"))
    rels = claims.get("relationships") or []
    questions: list[dict[str, Any]] = []

    has_control = False
    has_known_answer = False

    for i, r in enumerate(rels):
        cid = str(r.get("id") or f"claim_{i + 1}")
        verdict = str(r.get("verdict", "unverifiable"))
        src = str((r.get("evidence") or {}).get("source", ""))
        upper = cid.upper()
        if "CONTROL" in upper or src.lower().startswith(("control:", "random control:")):
            has_control = True
        if "KNOWN_ANSWER" in upper or src.lower().startswith("known answer:"):
            has_known_answer = True

        if r.get("spec_error"):
            skey = r.get("spec_error_key")
            questions.append({
                "id": f"Q_SPEC_{_slug(cid)}",
                "kind": "spec_error",
                "source_claim": cid,
                "question": (
                    f"Claim `{cid}` failed with a specification error on `{skey}`: "
                    f"{r.get('why')}. What declaration or rule fix resolves it?"
                ),
                "suggested_experiment": (
                    f"Run `python -m claimcheck.validate .` to check the exact header names "
                    f"and fix `{skey}` in context.toml."
                ),
                "context": {"verdict": verdict, "why": r.get("why"), "spec_error_key": skey},
                "answer": None,
            })
        elif verdict == "refuted":
            method = str(r.get("method", ""))
            if method == "pool_check":
                sugg = (
                    "Pooling across groups is not justified. Stratify the dataset by its "
                    "experimental condition (for example `surface` or `protocol`) and register "
                    "separate claims per condition."
                )
            elif method in ("mean", "fraction"):
                unit_lbl = r.get("resampling_unit") or "independent units"
                sugg = (
                    f"Register a paired `mean_diff` or `sign_test` claim comparing this arm "
                    f"against a fair control over `{unit_lbl}` to quantify the bias directly."
                )
            else:
                sugg = (
                    f"Add a stratified or paired follow-up claim testing why `{cid}` deviated "
                    f"from its prediction (observed {r.get('estimate')}, "
                    f"95% CI [{r.get('ci_lo')}, {r.get('ci_hi')}])."
                )
            questions.append({
                "id": f"Q_REFUTED_{_slug(cid)}",
                "kind": "refuted",
                "source_claim": cid,
                "question": (
                    f"Claim `{cid}` ({method}) was refuted: {r.get('why')}. "
                    f"What follow-up experiment tests the cause or revised hypothesis?"
                ),
                "suggested_experiment": sugg,
                "context": {
                    "method": method,
                    "claimed": r.get("claimed"),
                    "claimed_range": r.get("claimed_range"),
                    "estimate": r.get("estimate"),
                    "ci_lo": r.get("ci_lo"),
                    "ci_hi": r.get("ci_hi"),
                    "resampling_unit": r.get("resampling_unit"),
                    "n_units": r.get("n_units"),
                },
                "answer": None,
            })
        elif verdict == "unverifiable":
            n_u = r.get("n_units")
            unit = r.get("resampling_unit") or "unit"
            if isinstance(n_u, int) and n_u < 20:
                sugg = (
                    f"Increase the number of independent `{unit}` units from {n_u} "
                    f"(for example 4x to 10x more `{unit}`s) so the 95% CI narrows enough "
                    "to resolve the claimed bound."
                )
            else:
                sugg = (
                    "Check whether the interval straddles a bound or whether a paired difference "
                    "(`mean_diff`, `roc_auc_difference`, `bedroc_difference`) cancels shared "
                    "cohort variance."
                )
            questions.append({
                "id": f"Q_UNVERIFIABLE_{_slug(cid)}",
                "kind": "unverifiable",
                "source_claim": cid,
                "question": (
                    f"Claim `{cid}` ({r.get('method')}) returned unverifiable: {r.get('why')}. "
                    f"What cohort size, resampling unit, or estimator change would resolve it?"
                ),
                "suggested_experiment": sugg,
                "context": {
                    "method": r.get("method"),
                    "estimate": r.get("estimate"),
                    "ci_lo": r.get("ci_lo"),
                    "ci_hi": r.get("ci_hi"),
                    "resampling_unit": unit,
                    "n_units": n_u,
                },
                "answer": None,
            })

    if not rels and (root / "dice_lab.py").is_file():
        questions.append({
            "id": "Q_INITIAL_SCREENING",
            "kind": "untested",
            "source_claim": "",
            "question": (
                "No claims are registered yet. How should we screen `die_01` through `die_10` "
                "(max 3 dice per roll) across `felt` and `glass`?"
            ),
            "suggested_experiment": (
                "Call `claimcheck_roll_dice` in batches of up to 3 dice (for example `n_sessions=10` "
                "pilot or `60` sessions on `surface='felt'`, with `per_die_dir='data/per_die'`), "
                "inspect `claimcheck_get_dice_statistics`, and register fair-die null claims "
                "(`method = 'mean'`, `claimed = 3.5`, `resampling_unit = 'session'`) via `claimcheck_register_claim`."
            ),
            "context": {"n_claims": 0},
            "answer": None,
        })

    if rels and not has_control:
        questions.append({
            "id": "Q_MISSING_CONTROL",
            "kind": "missing_control",
            "source_claim": "",
            "question": (
                "This experiment has no registered random or null control claim. "
                "Which control claim should be added?"
            ),
            "suggested_experiment": (
                "Add a seeded random permutation or fair-vs-fair null claim beside the method "
                "in context.toml (include `CONTROL` in the claim `id`, e.g. `CTL1_..._CONTROL`)."
            ),
            "context": {"n_claims": len(rels)},
            "answer": None,
        })
    if rels and not has_known_answer:
        questions.append({
            "id": "Q_MISSING_KNOWN_ANSWER",
            "kind": "missing_known_answer",
            "source_claim": "",
            "question": (
                "This experiment has no registered known-answer claim. "
                "Which deterministic check should be added?"
            ),
            "suggested_experiment": (
                "Add an exact identity claim (column against a copy of itself, "
                "claimed = 1.0 or diff = 0.0, with `KNOWN_ANSWER` in the claim `id`)."
            ),
            "context": {"n_claims": len(rels)},
            "answer": None,
        })

    needs_surf, surf_list, missing_methods = _detect_multi_surface(root, rels)
    if needs_surf:
        miss_str = " and ".join(f"`{m}`" for m in missing_methods)
        questions.append({
            "id": "Q_SURFACE_POOL_AND_DIFF",
            "kind": "missing_comparison",
            "source_claim": "",
            "question": (
                f"This experiment tests multiple surfaces/conditions ({', '.join(surf_list)}) "
                f"with no adjudicated {miss_str} claim. Should the surfaces be pooled, and "
                "what is their adjudicated difference?"
            ),
            "suggested_experiment": (
                "Register `pool_check` (`group = \"session\"`, `protocol = \"surface\"`, "
                "`claimed = 1`, `resampling_unit = \"session\"`) to test protocol homogeneity, "
                "and `mean_diff` (`x` = `is_glass` or `is_first_die`, `y` = `face`, "
                "`claimed = 0.0`, `resampling_unit = \"session\"`) to adjudicate the surface "
                "difference formally instead of comparing means informally in chat."
            ),
            "context": {
                "surfaces": surf_list,
                "missing_methods": missing_methods,
            },
            "answer": None,
        })
    elif rels and (root / "dice_lab.py").is_file() and len(surf_list) == 1 and set(surf_list) < {"felt", "glass"}:
        missing_surf = sorted({"felt", "glass"} - set(surf_list))[0]
        questions.append({
            "id": f"Q_UNTESTED_SURFACE_{_slug(missing_surf)}",
            "kind": "untested_condition",
            "source_claim": "",
            "question": (
                f"Declared roll datasets only cover surface `{surf_list[0]}` and have not tested `{missing_surf}`. "
                f"Does any die behave differently on `{missing_surf}`?"
            ),
            "suggested_experiment": (
                f"Roll `die_01`..`die_10` in batches of up to 3 on `surface='{missing_surf}'` (or `surface='both'`), "
                f"register fair-die `mean = 3.5` claims on `{missing_surf}`, and test `pool_check` + `mean_diff`."
            ),
            "context": {"surfaces": surf_list, "missing_surface": missing_surf},
            "answer": None,
        })

    belief_path = root / "results" / "belief.json"
    if belief_path.is_file():
        belief = json.loads(belief_path.read_text(encoding="utf-8"))
        for idx, open_q in enumerate(belief.get("open_questions") or [], start=1):
            subj = open_q.get("subject", "?")
            pred = open_q.get("predicate", "?")
            obj = open_q.get("object", "?")
            questions.append({
                "id": f"Q_BELIEF_{idx}_{_slug(f'{subj}_{pred}_{obj}')}",
                "kind": "open_assumption",
                "source_claim": f"{subj} --{pred}--> {obj}",
                "question": (
                    f"Untested belief assumption `{subj} --{pred}--> {obj}` "
                    f"(status: {open_q.get('status', 'assumed')}). "
                    "What experiment and registered claim would test it?"
                ),
                "suggested_experiment": (
                    f"Register a relationship in context.toml testing `{subj}` against `{obj}` "
                    "and link it with `tested_by`."
                ),
                "context": open_q,
                "answer": None,
            })

    return questions


def _merge_existing_answers(root: Path, questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    prop_path = root / "results" / "proposals.json"
    if not prop_path.is_file():
        return questions
    try:
        old = json.loads(prop_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return questions
    old_by_id = {
        q["id"]: q.get("answer")
        for q in old.get("questions", [])
        if isinstance(q, dict) and q.get("id")
    }
    for q in questions:
        if q["id"] in old_by_id and old_by_id[q["id"]] is not None:
            q["answer"] = old_by_id[q["id"]]
    return questions


def write_proposals(root: Path | str, questions: list[dict[str, Any]]) -> tuple[Path, Path]:
    """Write results/proposals.json and human-readable results/proposals.md atomically."""
    root = Path(root).resolve()
    claims_path = root / "results" / "claims.json"
    project = root.name
    if claims_path.is_file():
        project = str(json.loads(claims_path.read_text(encoding="utf-8")).get("project", root.name))

    n_total = len(questions)
    n_ans = sum(1 for q in questions if q.get("answer"))
    doc = {
        "project": project,
        "root": str(root),
        "generated_at": _now_iso(),
        "n_questions": n_total,
        "n_answered": n_ans,
        "questions": questions,
    }
    json_path = root / "results" / "proposals.json"
    atomic_write_text(json_path, json.dumps(doc, indent=2) + "\n")

    md_lines = [
        f"# Open Questions and Proposed Experiments: {project}",
        "",
        f"Directory: `{root}`  ",
        f"Questions: {n_total - n_ans} open ({n_ans} answered, {n_total} total)",
        "",
    ]
    for q in questions:
        md_lines.append(f"## {q['id']} [{q['kind']}]")
        md_lines.append("")
        md_lines.append(f"**Question**: {q['question']}")
        md_lines.append("")
        ans = q.get("answer")
        if ans:
            by = ans.get("answered_by", "operator")
            at = ans.get("answered_at", "")
            exp_txt = ans.get("proposed_experiment", "")
            md_lines.append(f"**Proposed experiment** ({by}, {at}): {exp_txt}")
            if ans.get("expected_cost"):
                md_lines.append(f"**Expected cost**: {ans['expected_cost']}")
            if ans.get("next_claim_toml"):
                md_lines.append("")
                md_lines.append("```toml")
                md_lines.append(str(ans["next_claim_toml"]).strip())
                md_lines.append("```")
        else:
            md_lines.append(
                "**Answer**: *(unanswered; link an LLM via `--llm` or answer via "
                "`claimcheck.mcp_server`)*"
            )
        md_lines.append("")

    md_path = root / "results" / "proposals.md"
    atomic_write_text(md_path, "\n".join(md_lines))
    return json_path, md_path


def refresh_questions(root: Path | str) -> dict[str, Any]:
    """Extract current open questions, preserve existing answers, and write proposals files."""
    root = Path(root).resolve()
    questions = _merge_existing_answers(root, extract_questions(root))
    json_path, _ = write_proposals(root, questions)
    return json.loads(json_path.read_text(encoding="utf-8"))


def record_answer(
    root: Path | str,
    question_id: str,
    proposed_experiment: str,
    *,
    next_claim_toml: str = "",
    expected_cost: str = "",
    answered_by: str = "operator",
    rebuild_dashboard: bool = True,
) -> dict[str, Any]:
    """Write an experiment proposal directly beside `question_id` in results/proposals.json."""
    root = Path(root).resolve()
    doc = refresh_questions(root)
    matched = None
    for q in doc["questions"]:
        if q["id"] == question_id:
            q["answer"] = {
                "proposed_experiment": proposed_experiment.strip(),
                "next_claim_toml": next_claim_toml.strip(),
                "expected_cost": expected_cost.strip(),
                "answered_by": answered_by,
                "answered_at": _now_iso(),
            }
            matched = q
            break
    if matched is None:
        known = [q["id"] for q in doc["questions"]]
        raise KeyError(
            f"unknown question id {question_id!r}; known: {', '.join(known) or 'none'}"
        )
    write_proposals(root, doc["questions"])
    if rebuild_dashboard and (root / "results" / "claims.json").is_file():
        from claimcheck import dashboard as _dash
        _dash.build(root)
    return matched


def clear_answer(
    root: Path | str,
    question_id: str,
    *,
    rebuild_dashboard: bool = True,
) -> dict[str, Any]:
    """Clear a recorded answer on `question_id` in results/proposals.json."""
    root = Path(root).resolve()
    prop_path = root / "results" / "proposals.json"
    if not prop_path.is_file():
        if (root / "results" / "claims.json").is_file():
            doc = refresh_questions(root)
        else:
            raise KeyError(f"no proposals file at {prop_path}")
    else:
        doc = json.loads(prop_path.read_text(encoding="utf-8"))
    matched = None
    for q in doc.get("questions", []):
        if q.get("id") == question_id:
            q["answer"] = None
            matched = q
            break
    if matched is None:
        known = [q.get("id", "") for q in doc.get("questions", [])]
        raise KeyError(
            f"unknown question id {question_id!r}; known: {', '.join(known) or 'none'}"
        )
    write_proposals(root, doc["questions"])
    if rebuild_dashboard and (root / "results" / "claims.json").is_file():
        from claimcheck import dashboard as _dash
        _dash.build(root)
    return matched


# ---- Pluggable stdlib LLM backend ----------------------------------------------------------------
def _post_json(
    url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float = 60.0
) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"LLM endpoint returned HTTP {exc.code}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"could not reach LLM endpoint {url}: {exc}") from exc


def _prompt_for(project: str, question: dict[str, Any]) -> str:
    return (
        "You are a scientific advisor for a claimcheck experiment. "
        "Respond ONLY with a JSON object carrying keys "
        "`proposed_experiment` (2 concise sentences, plain scientific register, no em dashes), "
        "`expected_cost` (short runtime/compute estimate), and "
        "`next_claim_toml` (a valid `[[relationships]]` TOML block with id, x, y, kind, method, "
        "claimed or claimed_range, resampling_unit).\n\n"
        f"Project: {project}\n"
        f"Question ID: {question['id']}\n"
        f"Kind: {question['kind']}\n"
        f"Question: {question['question']}\n"
        f"Context: {json.dumps(question.get('context', {}))}\n"
    )


def _parse_llm_json(text: str) -> dict[str, str]:
    text = text.strip()
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and obj.get("proposed_experiment"):
                return {
                    "proposed_experiment": str(obj.get("proposed_experiment", "")),
                    "expected_cost": str(obj.get("expected_cost", "")),
                    "next_claim_toml": str(obj.get("next_claim_toml", "")),
                }
        except json.JSONDecodeError:
            pass
    return {"proposed_experiment": text[:1000], "expected_cost": "", "next_claim_toml": ""}


def call_llm(
    prompt: str,
    *,
    provider: str | None = None,
    model: str | None = None,
    url: str | None = None,
    api_key: str | None = None,
    poster=_post_json,
) -> tuple[dict[str, str], str]:
    """Call OpenAI-compatible, Gemini, or Anthropic API using only the standard library."""
    env_url = url or os.environ.get("CLAIMCHECK_LLM_URL", "")
    env_provider = (provider or os.environ.get("CLAIMCHECK_LLM_PROVIDER", "")).lower()
    if not env_provider:
        if env_url or os.environ.get("OPENAI_API_KEY"):
            env_provider = "openai"
        elif os.environ.get("GEMINI_API_KEY"):
            env_provider = "gemini"
        elif os.environ.get("ANTHROPIC_API_KEY"):
            env_provider = "anthropic"
        else:
            raise RuntimeError(
                "No LLM backend configured. Set CLAIMCHECK_LLM_URL (e.g. Ollama), "
                "OPENAI_API_KEY, GEMINI_API_KEY, or ANTHROPIC_API_KEY, or connect via "
                "`python -m claimcheck.mcp_server`."
            )

    if env_provider == "openai":
        mdl = model or os.environ.get("CLAIMCHECK_LLM_MODEL") or "gpt-4o-mini"
        if env_url and not env_url.endswith("/chat/completions"):
            endpoint = env_url.rstrip("/") + "/chat/completions"
        else:
            endpoint = env_url or "https://api.openai.com/v1/chat/completions"
        key = (
            api_key
            or os.environ.get("CLAIMCHECK_LLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY", "")
        )
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        payload_oa = {
            "model": mdl,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
        }
        data = poster(endpoint, payload_oa, headers)
        text = data["choices"][0]["message"]["content"]
        return _parse_llm_json(text), f"openai:{mdl}"

    if env_provider == "gemini":
        mdl = model or os.environ.get("CLAIMCHECK_LLM_MODEL") or "gemini-2.5-flash"
        key = (
            api_key
            or os.environ.get("CLAIMCHECK_LLM_API_KEY")
            or os.environ.get("GEMINI_API_KEY", "")
        )
        if not key:
            raise RuntimeError("GEMINI_API_KEY is required for provider 'gemini'")
        default_gem = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{mdl}:generateContent?key={key}"
        )
        endpoint = env_url or default_gem
        data = poster(endpoint, {"contents": [{"parts": [{"text": prompt}]}]}, {})
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        return _parse_llm_json(text), f"gemini:{mdl}"

    if env_provider == "anthropic":
        mdl = model or os.environ.get("CLAIMCHECK_LLM_MODEL") or "claude-sonnet-4-20250514"
        key = (
            api_key
            or os.environ.get("CLAIMCHECK_LLM_API_KEY")
            or os.environ.get("ANTHROPIC_API_KEY", "")
        )
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is required for provider 'anthropic'")
        endpoint = env_url or "https://api.anthropic.com/v1/messages"
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
        payload_an = {
            "model": mdl,
            "max_tokens": 600,
            "messages": [{"role": "user", "content": prompt}],
        }
        data = poster(endpoint, payload_an, headers)
        text = data["content"][0]["text"]
        return _parse_llm_json(text), f"anthropic:{mdl}"

    raise RuntimeError(
        f"unknown LLM provider {env_provider!r}; use openai, gemini, or anthropic"
    )


def propose_with_llm(
    root: Path | str,
    *,
    provider: str | None = None,
    model: str | None = None,
    url: str | None = None,
    api_key: str | None = None,
    overwrite: bool = False,
    poster=_post_json,
) -> dict[str, Any]:
    """Refresh open questions and ask the configured LLM to answer each unanswered question."""
    root = Path(root).resolve()
    doc = refresh_questions(root)
    for q in doc["questions"]:
        if q.get("answer") is not None and not overwrite:
            continue
        parsed, who = call_llm(
            _prompt_for(doc["project"], q),
            provider=provider, model=model, url=url, api_key=api_key, poster=poster,
        )
        q["answer"] = {**parsed, "answered_by": who, "answered_at": _now_iso()}
    write_proposals(root, doc["questions"])
    if (root / "results" / "claims.json").is_file():
        from claimcheck import dashboard as _dash
        _dash.build(root)
    return json.loads((root / "results" / "proposals.json").read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m claimcheck.propose",
        description="Extract open questions from claimcheck results and propose experiments.",
    )
    ap.add_argument("root", type=Path, help="experiment directory containing results/claims.json")
    ap.add_argument(
        "--llm", action="store_true",
        help="ask the configured LLM backend to answer unanswered questions",
    )
    ap.add_argument(
        "--provider", choices=("openai", "gemini", "anthropic"), help="LLM provider override"
    )
    ap.add_argument("--model", help="LLM model override")
    ap.add_argument("--url", help="custom OpenAI-compatible or provider endpoint URL")
    ap.add_argument(
        "--overwrite", action="store_true", help="re-answer questions that already have answers"
    )
    ap.add_argument("--answer", metavar="QUESTION_ID", help="record an answer beside QUESTION_ID")
    ap.add_argument("--experiment", default="", help="proposed experiment text (with --answer)")
    ap.add_argument(
        "--claim-toml", default="", help="candidate [[relationships]] TOML block (with --answer)"
    )
    ap.add_argument("--cost", default="", help="expected compute/time cost (with --answer)")
    ap.add_argument("--by", default="operator", help="who wrote the answer (with --answer)")
    ap.add_argument("--json", action="store_true", help="print proposals JSON to stdout")
    a = ap.parse_args(argv)

    if a.answer:
        if not a.experiment:
            ap.error("--experiment is required with --answer")
        row = record_answer(
            a.root, a.answer, a.experiment,
            next_claim_toml=a.claim_toml, expected_cost=a.cost, answered_by=a.by,
        )
        out_msg = (
            json.dumps(row, indent=2)
            if a.json
            else f"answered {row['id']} in {a.root / 'results' / 'proposals.json'}"
        )
        print(out_msg)
        return 0

    if a.llm:
        doc = propose_with_llm(
            a.root, provider=a.provider, model=a.model, url=a.url, overwrite=a.overwrite
        )
    else:
        doc = refresh_questions(a.root)
    if a.json:
        print(json.dumps(doc, indent=2))
    else:
        n_open = doc["n_questions"] - doc["n_answered"]
        print(
            f"{n_open} open question(s) ({doc['n_answered']} answered, "
            f"{doc['n_questions']} total) -> {a.root / 'results' / 'proposals.json'}"
        )
        for q in doc["questions"]:
            mark = "ANSWERED" if q.get("answer") else "OPEN    "
            print(f"  {mark}  {q['id']}  [{q['kind']}]  {q['question']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
