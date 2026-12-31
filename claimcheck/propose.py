"""List the questions that the verdicts leave open, and collect proposals for the next experiment.

A claim that was refuted or could not be checked leaves a question behind. So does a project without a control, and
so does an assumption that nothing has tested yet. This module finds such questions by fixed rules, each with a first
suggestion, and writes them to `results/proposals.json` and `results/proposals.md`. The answers stand beside the
questions there. A person can give them on the command line, an AI assistant through `claimcheck.mcp_server`, and a
language model can be asked here.

    # List the open questions. This needs no language model.
    python -m claimcheck.propose my_project

    # Answer one of them.
    python -m claimcheck.propose my_project --answer Q_REFUTED_my_claim \\
        --experiment "60 sessions instead of 6" --cost "10 s CPU" --by "operator"

    # Ask a language model about every question that has no answer: one on this computer, or one with a key.
    CLAIMCHECK_LLM_URL=http://localhost:11434/v1 CLAIMCHECK_LLM_MODEL=llama3.2 \\
        python -m claimcheck.propose my_project --llm
    ANTHROPIC_API_KEY=... python -m claimcheck.propose my_project --llm

`docs/propose_and_mcp.md` lists the other providers and the settings.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import http.client
import json
import os
import re
import shlex
import sys
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from claimcheck._io import atomic_write_text, command, only_writer, read_json
from claimcheck.relate import read_verdicts

__all__ = [
    "DEFAULT_ENDPOINTS",
    "DEFAULT_MODELS",
    "answer_command",
    "ask_model",
    "call_llm",
    "clear_answer",
    "extract_questions",
    "propose_with_llm",
    "record_answer",
    "refresh_questions",
    "write_proposals",
]


def _now_iso() -> str:
    """The time now, in UTC and in the form of ISO 8601."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _slug(text: str) -> str:
    """The text as part of an id: letters of any alphabet, digits and `_`, 64 at most. If none is left, `item`."""
    return re.sub(r"\W+", "_", text).strip("_")[:64] or "item"


def answer_command(question_id: str) -> str:
    """The command that writes an answer to a question, for the page and for `proposals.md`."""
    return f'python -m claimcheck.propose . --answer {shlex.quote(question_id)} --experiment "what to do next"'


def _surfaces_in(path: Path) -> set[str]:
    """What stands in the column `surface` of a table of rolls. A file that is missing or cannot be read has none."""
    try:
        with path.open(newline="", encoding="utf-8-sig") as fh:
            return {(row.get("surface") or "").strip() for row in csv.DictReader(fh)} - {""}
    except (OSError, UnicodeDecodeError, csv.Error):
        return set()


def _question(
    qid: str, kind: str, question: str, suggestion: str, context: dict[str, Any], source_claim: str = ""
) -> dict[str, Any]:
    """One question without an answer, with its keys in the order that `proposals.json` has."""
    return {
        "id": qid,
        "kind": kind,
        "source_claim": source_claim,
        "question": question,
        "suggested_experiment": suggestion,
        "context": context,
        "answer": None,
    }


def _control_and_known_answer(rels: list[dict[str, Any]]) -> tuple[bool, bool]:
    """Whether one of the claims is a control, and whether one has a known answer.

    Both test the method itself: a control is a claim where nothing should be found, and with a known answer the result
    is certain beforehand. They are known by their id, or by the source that they name.
    """
    has_control = False
    has_known_answer = False
    for r in rels:
        cid = str(r.get("id") or "").upper()
        source = str((r.get("evidence") or {}).get("source", "")).lower()
        if "CONTROL" in cid or source.startswith(("control:", "random control:")):
            has_control = True
        if "KNOWN_ANSWER" in cid or source.startswith("known answer:"):
            has_known_answer = True
    return has_control, has_known_answer


def _spec_error_question(cid: str, r: dict[str, Any]) -> dict[str, Any]:
    """The question about a claim that is not written correctly, so that nothing was computed for it."""
    return _question(
        f"Q_SPEC_{_slug(cid)}",
        "spec_error",
        f"Claim `{cid}` failed with a specification error: {r.get('why')}. What has to change?",
        "Run `python -m claimcheck.validate .`. It names what to correct.",
        {
            "verdict": str(r.get("verdict", "unverifiable")),
            "why": r.get("why"),
            "spec_error_key": r.get("spec_error_key"),
        },
        source_claim=cid,
    )


def _refuted_question(cid: str, r: dict[str, Any]) -> dict[str, Any]:
    """The question about a claim that the data speak against. What to try next depends on the method."""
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
    keys = ("claimed", "claimed_range", "estimate", "ci_lo", "ci_hi", "resampling_unit", "n_units")
    return _question(
        f"Q_REFUTED_{_slug(cid)}",
        "refuted",
        f"Claim `{cid}` ({method}) was refuted: {r.get('why')}. "
        f"What follow-up experiment tests the cause or revised hypothesis?",
        sugg,
        {"method": method, **{k: r.get(k) for k in keys}},
        source_claim=cid,
    )


def _unverifiable_question(cid: str, r: dict[str, Any]) -> dict[str, Any]:
    """The question about a claim where the data cannot tell.

    With fewer than 20 independent units, more of them are the first thing to try. The limit of 20 is our choice.
    """
    n_u = r.get("n_units")
    unit = r.get("resampling_unit")
    if isinstance(n_u, int) and n_u < 20:
        # Without a resampling unit each row counts as independent.
        sugg = (
            f"Look at the reason first. The number of independent units ({f'`{unit}`' if unit else 'rows'}) is {n_u}, "
            "and collecting more of them is usually what helps."
        )
    else:
        sugg = (
            "Mend what the reason names. If it is an interval that straddles a bound, add units, or claim a "
            "paired difference (`mean_diff`, `roc_auc_difference`, `bedroc_difference`), which cancels shared "
            "cohort variance."
        )
    return _question(
        f"Q_UNVERIFIABLE_{_slug(cid)}",
        "unverifiable",
        f"Claim `{cid}` ({r.get('method')}) returned unverifiable: {r.get('why')}. "
        f"What cohort size, resampling unit, or estimator change would resolve it?",
        sugg,
        {
            "method": r.get("method"),
            "estimate": r.get("estimate"),
            "ci_lo": r.get("ci_lo"),
            "ci_hi": r.get("ci_hi"),
            "resampling_unit": unit or "unit",
            "n_units": n_u,
        },
        source_claim=cid,
    )


def _surface_questions(root: Path, rels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """At most one question for the dice tutorial: about a missing comparison of the two surfaces, or about dice that
    were rolled on only one of them.

    `pool_check` tests whether the rolls on both may be pooled, and `mean_diff` says how far they are apart.
    """
    try:
        ctx = tomllib.loads((root / "context.toml").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        ctx = {}
    datasets = [d for d in ctx.get("datasets") or [] if isinstance(d, dict)]
    surfaces = {s for d in datasets for file in d.get("files") or [] for s in _surfaces_in(root / str(file))}
    if len(surfaces) > 1:
        # Claims that are declared but not checked yet count too.
        declared = [r for r in ctx.get("relationships") or [] if isinstance(r, dict)]
        methods = {str(r.get("method")) for r in [*rels, *declared]}
        missing = [m for m in ("pool_check", "mean_diff") if m not in methods]
        if not missing:
            return []
        return [
            _question(
                "Q_SURFACE_POOL_AND_DIFF",
                "missing_comparison",
                f"This experiment tests multiple surfaces/conditions ({', '.join(sorted(surfaces))}) "
                f"with no adjudicated {' and '.join(f'`{m}`' for m in missing)} claim. Should the surfaces be pooled, "
                "and what is their adjudicated difference?",
                "Register a `pool_check` claim on whether the surfaces may be pooled and a "
                "`mean_diff` claim on their difference, both with this experiment's independent "
                "unit as `resampling_unit`.",
                {"surfaces": sorted(surfaces), "missing_methods": missing},
            )
        ]
    if rels and surfaces in ({"felt"}, {"glass"}):
        (rolled,) = surfaces
        other = "glass" if rolled == "felt" else "felt"
        return [
            _question(
                f"Q_UNTESTED_SURFACE_{other}",
                "untested_condition",
                f"Declared roll datasets only cover surface `{rolled}` and have not tested `{other}`. "
                f"Does any die behave differently on `{other}`?",
                f"Roll `die_01`..`die_10` in batches of up to 3 on `surface='{other}'` (or `surface='both'`), "
                f"register fair-die `mean = 3.5` claims on `{other}`, and test `pool_check` + `mean_diff`.",
                {"surfaces": [rolled], "missing_surface": other},
            )
        ]
    return []


def _belief_questions(root: Path) -> list[dict[str, Any]]:
    """One question for each statement in `[belief]` that is assumed, untested, or has evidence on both sides."""
    belief_path = root / "results" / "belief.json"
    if not belief_path.is_file():
        return []
    belief = read_json(belief_path)
    questions = []
    for idx, open_q in enumerate(belief.get("open_questions") or [], start=1):
        subj = open_q.get("subject", "?")
        pred = open_q.get("predicate", "?")
        obj = open_q.get("object", "?")
        questions.append(
            _question(
                f"Q_BELIEF_{idx}_{_slug(f'{subj}_{pred}_{obj}')}",
                "open_assumption",
                f"Untested belief assumption `{subj} --{pred}--> {obj}` "
                f"(status: {open_q.get('status', 'assumed')}). "
                "What experiment and registered claim would test it?",
                f"Register a relationship in context.toml testing `{subj}` against `{obj}` "
                "and link it with `tested_by`.",
                open_q,
                source_claim=f"{subj} --{pred}--> {obj}",
            )
        )
    return questions


def extract_questions(root: Path | str) -> list[dict[str, Any]]:
    """The questions that the results of a project leave open, found by fixed rules.

    Parameters
    ----------
    root
        The project folder. The claims in it have to be checked already.

    Returns
    -------
    list of dict
        For each question its `id` and `kind`, the `source_claim` that it comes from, the `question` itself, a
        `suggested_experiment`, the numbers behind it as `context`, and the `answer` that `results/proposals.json`
        holds for it, or None.

    Raises
    ------
    FileNotFoundError
        If there is no `results/claims.json`. The message says how to make it.
    ProjectError
        If one of the files with the results is damaged.
    """
    root = Path(root).resolve()
    rels = read_verdicts(root).get("relationships") or []
    has_control, has_known_answer = _control_and_known_answer(rels)
    questions: list[dict[str, Any]] = []

    # One question for each claim that does not come out as `agrees`.
    for i, r in enumerate(rels):
        cid = str(r.get("id") or f"claim_{i + 1}")
        verdict = str(r.get("verdict", "unverifiable"))
        if r.get("spec_error"):
            questions.append(_spec_error_question(cid, r))
        elif verdict == "refuted":
            questions.append(_refuted_question(cid, r))
        elif verdict == "unverifiable":
            questions.append(_unverifiable_question(cid, r))

    # Claims, but none that tests the method itself.
    if rels and not has_control:
        questions.append(
            _question(
                "Q_MISSING_CONTROL",
                "missing_control",
                "This experiment has no registered random or null control claim. Which control claim should be added?",
                "Add a claim that should find nothing, such as the correlation with a column of random numbers, "
                "claimed = 0. Put `CONTROL` in its `id`.",
                {"n_claims": len(rels)},
            )
        )
    if rels and not has_known_answer:
        questions.append(
            _question(
                "Q_MISSING_KNOWN_ANSWER",
                "missing_known_answer",
                "This experiment has no registered known-answer claim. Which deterministic check should be added?",
                "Add a claim whose answer is certain, such as the correlation of a column with a copy of itself, "
                "claimed = 1. Put `KNOWN_ANSWER` in its `id`.",
                {"n_claims": len(rels)},
            )
        )

    # The dice tutorial, which is the only project with a `dice_lab.py`, has questions of its own.
    if (root / "dice_lab.py").is_file():
        if not rels:
            questions.append(
                _question(
                    "Q_INITIAL_SCREENING",
                    "untested",
                    "No claims are registered yet. How should we screen `die_01` through `die_10` "
                    "(max 3 dice per roll) across `felt` and `glass`?",
                    "Call `claimcheck_roll_dice` in batches of up to 3 dice (for example `n_sessions=10` "
                    "pilot or `60` sessions on `surface='felt'`, with `per_die_dir='data/per_die'`), "
                    "inspect `claimcheck_get_dice_statistics`, and register fair-die null claims (`method = 'mean'`, "
                    "`claimed = 3.5`, `resampling_unit = 'session'`) via `claimcheck_register_claim`.",
                    {"n_claims": 0},
                )
            )
        questions += _surface_questions(root, rels)

    questions += _belief_questions(root)
    return _with_answers(root, questions)


def _with_answers(root: Path, questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The questions, with the answers that `proposals.json` already holds for them."""

    # A question is known by its kind and by what it asks about. Its id does not do: the one about a belief has the
    # place in the list in it, and that changes when an earlier question is settled.
    def key(q: dict[str, Any]) -> tuple[Any, Any]:
        return q.get("kind"), q.get("source_claim") or q["id"]

    prop_path = root / "results" / "proposals.json"
    if not prop_path.is_file():
        return questions
    doc = read_json(prop_path)
    asked = doc.get("questions") if isinstance(doc, dict) else None
    old = [q for q in asked or [] if isinstance(q, dict) and q.get("id")]
    # Two beliefs can say the same, each with evidence of its own. So first come the questions of which nothing has
    # changed. What is left over goes to the others, because the numbers or the evidence of a question may be new.
    waiting = list(questions)
    for unchanged in (True, False):
        for q in list(waiting):
            same = [o for o in old if key(o) == key(q) and (o.get("context") == q["context"] or not unchanged)]
            if same:
                q["answer"] = same[0].get("answer")
                old.remove(same[0])
                waiting.remove(q)
    return questions


def write_proposals(root: Path | str, questions: list[dict[str, Any]]) -> tuple[Path, Path]:
    """Write the questions and answers to `results/proposals.json`, and as a page to read to `results/proposals.md`.

    Parameters
    ----------
    root
        The project folder.
    questions
        The questions, as `extract_questions` returns them.

    Returns
    -------
    tuple of Path
        The JSON file and the page.
    """
    root = Path(root).resolve()
    claims_path = root / "results" / "claims.json"
    project = root.name
    if claims_path.is_file():
        project = str(json.loads(claims_path.read_text(encoding="utf-8")).get("project", root.name))

    n_total = len(questions)
    n_ans = sum(1 for q in questions if q.get("answer"))
    doc = {
        "project": project,
        "generated_at": _now_iso(),
        "n_questions": n_total,
        "n_answered": n_ans,
        "questions": questions,
    }
    json_path = root / "results" / "proposals.json"
    atomic_write_text(json_path, json.dumps(doc, indent=2) + "\n")

    # The page has one section for each question.
    md_lines = [
        f"# Open Questions and Proposed Experiments: {project}",
        "",
        f"Directory: `{root.name}`  ",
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
                f"**Answer**: none yet. To write one, run this in the project folder: `{answer_command(q['id'])}`"
            )
        md_lines.append("")

    md_path = root / "results" / "proposals.md"
    atomic_write_text(md_path, "\n".join(md_lines))
    return json_path, md_path


def refresh_questions(root: Path | str) -> dict[str, Any]:
    """Find the open questions anew and write them down, with the answers that are there already.

    A question that a new run has settled is gone, and its answer with it.

    Parameters
    ----------
    root
        The project folder.

    Returns
    -------
    dict
        The content of `results/proposals.json`.
    """
    with only_writer(root):
        return _refresh(Path(root).resolve())


def _refresh(root: Path) -> dict[str, Any]:
    """The work of `refresh_questions`, for a caller that holds the lock of the project already.

    Taking the lock a second time would wait forever.
    """
    json_path, _ = write_proposals(root, extract_questions(root))
    return json.loads(json_path.read_text(encoding="utf-8"))


def _find_question(doc: dict[str, Any], question_id: str) -> dict[str, Any]:
    """The question with this id. If there is none, the `KeyError` names all the ids."""
    questions = doc.get("questions", [])
    matched = next((q for q in questions if q.get("id") == question_id), None)
    if matched is None:
        known = [q.get("id", "") for q in questions]
        raise KeyError(f"unknown question id {question_id!r}; known: {', '.join(known) or 'none'}")
    return matched


def _build_dashboard(root: Path) -> None:
    """Make the page anew, so that it shows the answers as they are now. Without verdicts there is nothing to show."""
    if (root / "results" / "claims.json").is_file():
        from claimcheck import dashboard as _dash

        _dash.build(root)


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
    """Write a proposed experiment beside an open question.

    Parameters
    ----------
    root
        The project folder.
    question_id
        The id of the question, as in `results/proposals.json`.
    proposed_experiment
        What to do next, in words.
    next_claim_toml
        The claim that the experiment would test, as a `[[relationships]]` block.
    expected_cost
        What it would cost, for example in computer time.
    answered_by
        The name of the person or the model.
    rebuild_dashboard
        Whether to show the answer in `results/dashboard.html` right away.

    Returns
    -------
    dict
        The question with its answer.

    Raises
    ------
    KeyError
        If no question has this id. The questions are found anew first, so a settled one is not there.
    """
    root = Path(root).resolve()
    with only_writer(root):
        doc = _refresh(root)
        matched = _find_question(doc, question_id)
        matched["answer"] = {
            "proposed_experiment": proposed_experiment.strip(),
            "next_claim_toml": next_claim_toml.strip(),
            "expected_cost": expected_cost.strip(),
            "answered_by": answered_by,
            "answered_at": _now_iso(),
        }
        write_proposals(root, doc["questions"])
    if rebuild_dashboard:
        _build_dashboard(root)
    return matched


def clear_answer(
    root: Path | str,
    question_id: str,
    *,
    rebuild_dashboard: bool = True,
) -> dict[str, Any]:
    """Take back the answer to a question. The question stays open.

    Parameters
    ----------
    root
        The project folder.
    question_id
        The id of the question, as in `results/proposals.json`.
    rebuild_dashboard
        Whether to take the answer out of `results/dashboard.html` right away.

    Returns
    -------
    dict
        The question without its answer.

    Raises
    ------
    KeyError
        If no question has this id. The questions are found anew first, so a settled one is not there.
    """
    root = Path(root).resolve()
    with only_writer(root):
        doc = _refresh(root)
        matched = _find_question(doc, question_id)
        matched["answer"] = None
        write_proposals(root, doc["questions"])
    if rebuild_dashboard:
        _build_dashboard(root)
    return matched


# From here on: asking a language model. The requests are plain HTTP from the standard library, so nobody has to
# install the package of a provider.

#: The model to ask when nobody names one. The dashboard reads it here too.
DEFAULT_MODELS: dict[str, str] = {
    "anthropic": "claude-sonnet-5-6",
    "ollama": "llama3.2",
    "openai": "gpt-4o-mini",
    "gemini": "gemini-2.5-flash",
}

#: The address where each provider takes requests.
DEFAULT_ENDPOINTS: dict[str, str] = {
    "anthropic": "https://api.anthropic.com/v1/messages",
    "ollama": "http://localhost:11434/v1/chat/completions",
    "openai": "https://api.openai.com/v1/chat/completions",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
}

#: The environment variable that holds the key of each provider. Ollama is not here, because it needs none.
_KEY_VARIABLES = {
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}

#: How long a reply may be, in tokens, which are pieces of words. Models that think before they write use some of them
#: for that. Anthropic is the only provider here that is told a limit.
_MAX_REPLY_TOKENS = 16000

#: An address that may be asked. `urllib` would open a file as well, so it has to begin with http. Errors quote the
#: address, so one with a password before an `@` is refused.
_HTTP_ADDRESS = re.compile(
    r"https?://(\[[0-9a-f:.]+\]|[^\x00-\x20\x7f/?#@:\[\]]+)(:\d+)?([/?#][^\x00-\x20\x7f]*)?", re.I
)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Turns a redirect into an error. `urllib` would follow it, and send the key along to an address nobody chose."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        """No request to follow the redirect with. `urllib` then raises an `HTTPError`."""
        return None


def _without_secrets(text: str, key: str) -> str:
    """The text without the key, and without what follows the `?` in an address, where some services take a key.

    Call it before a text is cut short, because half a key would not be recognised.
    """
    # A shorter key is a placeholder such as "ollama", which can be part of other words.
    if len(key) >= 8:
        text = text.replace(key, "[key]")
    return re.sub(r"(https?://[^\s?#'\"<>]*)\?[^\s'\"<>]*", r"\1", text, flags=re.I)


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float = 180.0) -> dict[str, Any]:
    """Send a request with JSON in it, and return the JSON that comes back. Everything that fails is a `RuntimeError`.

    `timeout` is how many seconds the other side may stay silent.
    """
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.build_opener(_NoRedirect).open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        # The page that comes with an error often says what is wrong. If it cannot be read, do without.
        body = b""
        with contextlib.suppress(OSError, http.client.HTTPException):
            body = exc.read()
        raise RuntimeError(
            f"LLM endpoint {url} returned HTTP {exc.code}: {body.decode('utf-8', errors='replace')}"
        ) from None
    except (OSError, http.client.HTTPException, ValueError) as exc:
        # OSError covers a server that cannot be reached or says nothing, ValueError a reply that is not JSON.
        raise RuntimeError(f"no usable reply from LLM endpoint {url} ({type(exc).__name__}: {exc})") from None


def _setting(name: str) -> str:
    """An environment variable without spaces around it, or "" if it is not set."""
    return os.environ.get(name, "").strip()


def _environment_provider() -> str:
    """The provider that the environment stands for, or "" if there is none.

    That is the one in `CLAIMCHECK_LLM_PROVIDER`, else an OpenAI-compatible server if there is an address, else the
    first provider whose key is set.
    """
    named = _setting("CLAIMCHECK_LLM_PROVIDER").lower()
    if named or _setting("CLAIMCHECK_LLM_URL"):
        return named or "openai"
    return next((p for p, name in _KEY_VARIABLES.items() if _setting(name)), "")


def _environment_backend(provider: str, *, from_page: bool) -> tuple[str, str, str]:
    """The model, the address and the key that the environment holds for a provider, each "" if there is none.

    The variables `CLAIMCHECK_LLM_...` describe one server, that of `_environment_provider`. Somebody at the dashboard
    can pick another provider, and then they do not count, so that the key of a lab's own server goes nowhere else. The
    command line sends them to whichever provider it is given.
    """
    own_key = _setting(_KEY_VARIABLES[provider]) if provider in _KEY_VARIABLES else ""
    if from_page and _environment_provider() not in ("", provider):
        return "", "", own_key
    return (
        _setting("CLAIMCHECK_LLM_MODEL"),
        _setting("CLAIMCHECK_LLM_URL"),
        _setting("CLAIMCHECK_LLM_API_KEY") or own_key,
    )


def _reply_text(provider: str, data: Any) -> str:
    """The text of the answer in a provider's reply.

    It is found by the type of the parts, because a model that thinks first sends its thoughts as a part of their own.
    """
    try:
        if provider == "anthropic":
            stop = data.get("stop_reason")
            text = "\n".join(str(b["text"]) for b in data["content"] if b.get("type") == "text")
        elif provider == "gemini":
            cand = data["candidates"][0]
            stop = cand.get("finishReason")
            text = "".join(str(p["text"]) for p in cand["content"]["parts"] if "text" in p and not p.get("thought"))
        else:
            choice = data["choices"][0]
            stop = choice.get("finish_reason")
            text = str(choice["message"]["content"] or "")
    except (KeyError, IndexError, TypeError, AttributeError):
        raise RuntimeError(f"the reply from {provider} does not have the expected shape: {json.dumps(data)}") from None
    if stop == "refusal" or not text.strip():
        raise RuntimeError(f"{provider} gave no answer (it stopped because of: {stop or 'not stated'})")
    return text.strip()


def ask_model(
    prompt: str,
    *,
    provider: str,
    model: str = "",
    url: str = "",
    api_key: str = "",
    url_from_page: bool = False,
    poster: Any = None,
) -> tuple[str, str]:
    """Send one prompt to a language model and return its answer.

    A model, an address or a key that is not given comes from the environment. If there is none either, the model and
    the address are the defaults of the provider.

    Parameters
    ----------
    prompt
        What to ask.
    provider
        One of the names in `DEFAULT_ENDPOINTS`.
    model, url, api_key
        Which model to ask, where, and with which key.
    url_from_page
        Whether the dashboard asks, where anybody can type an address into the page. If `url` is given then, no key
        from the environment goes to it.
    poster
        A function that sends the request in the place of `_post_json`, for tests.

    Returns
    -------
    tuple of str
        The answer, and who gave it, as `provider:model`.

    Raises
    ------
    RuntimeError
        If something is missing, or if no answer comes back. The message is free of the key.
    """
    if provider not in DEFAULT_ENDPOINTS:
        raise RuntimeError(f"unknown LLM provider {provider!r}; use {', '.join(DEFAULT_ENDPOINTS)}")
    # What was given comes first, then the environment, then the default. A key that was copied often ends in a line
    # break, which does not belong to it.
    url = url.strip()
    api_key = api_key.strip()
    env_model, env_address, env_key = _environment_backend(provider, from_page=url_from_page)
    mdl = model or env_model or DEFAULT_MODELS[provider]
    own_address = DEFAULT_ENDPOINTS[provider].format(model=urllib.parse.quote(mdl, safe="/"))
    endpoint = url or env_address or own_address
    # A server of this kind is often named by its base address, such as http://localhost:11434/v1.
    if provider in ("openai", "ollama") and not endpoint.endswith("/chat/completions"):
        endpoint = endpoint.rstrip("/") + "/chat/completions"
    key = api_key or ("" if url and url_from_page else env_key)
    if not key and provider in ("anthropic", "gemini"):
        raise RuntimeError(
            f"{provider} needs an API key: set {_KEY_VARIABLES[provider]}, or type one in the API "
            "Key box of the dashboard. An address typed there gets only the key typed beside it"
        )
    # Look at the key here, because the error of `http.client` about such a key quotes all of it.
    if re.search(r"[^\x20-\x7e]", key):
        raise RuntimeError(
            "the API key was not sent: there is a line break or another character in it that no key has"
        )
    if not _HTTP_ADDRESS.fullmatch(endpoint):
        raise RuntimeError(
            "the LLM's address must be http:// or https:// and a host name, without a user name, a password or a space"
        )

    # Each provider wants the prompt and the key in its own form. Gemini would also take the key in the address, as
    # `?key=`, but an address ends up in logs and messages. With a low temperature an answer depends less on chance.
    message = {"role": "user", "content": prompt}
    headers: dict[str, str] = {}
    payload: dict[str, Any]
    if provider == "anthropic":
        payload = {"model": mdl, "max_tokens": _MAX_REPLY_TOKENS, "messages": [message]}
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    elif provider == "gemini":
        payload = {"contents": [{"parts": [{"text": prompt}]}]}
        headers = {"x-goog-api-key": key}
    else:
        payload = {"model": mdl, "temperature": 0.2, "messages": [message]}
        if key:
            headers = {"Authorization": f"Bearer {key}"}
    # An error can quote what the server said, and the server can quote the key. So take the key out before the text is
    # cut short.
    try:
        reply = _reply_text(provider, (poster or _post_json)(endpoint, payload, headers))
    except RuntimeError as exc:
        raise RuntimeError(_without_secrets(str(exc), key)[:600]) from None
    return reply, f"{provider}:{mdl}"


def _prompt_for(project: str, question: dict[str, Any]) -> str:
    """What to ask a model about one question, and the form in which it should answer."""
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
    """The proposal in the reply of a model: its experiment, the cost and the claim.

    A model can write around the JSON that it was asked for, so everything from the first `{` to the last `}` is
    tried. If that is no proposal, the first 1000 characters of the reply are taken as the experiment.
    """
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
    poster: Any = None,
) -> tuple[dict[str, str], str]:
    """Ask a language model for a proposal.

    Parameters
    ----------
    prompt
        What to ask.
    provider, model, url, api_key, poster
        As for `ask_model`. If no provider is given, the one in `CLAIMCHECK_LLM_PROVIDER` counts, else an address
        stands for an OpenAI-compatible server, else it is the first provider whose key is set.

    Returns
    -------
    tuple of dict and str
        The proposal as `proposed_experiment`, `expected_cost` and `next_claim_toml`, and who gave it.

    Raises
    ------
    RuntimeError
        If no model is set up, or if no answer comes back.
    """
    named = (provider or _setting("CLAIMCHECK_LLM_PROVIDER")).lower()
    chosen = named or ("openai" if url else _environment_provider())
    if not chosen:
        raise RuntimeError(
            "No LLM backend configured. Set CLAIMCHECK_LLM_URL (e.g. Ollama), "
            "OPENAI_API_KEY, GEMINI_API_KEY, or ANTHROPIC_API_KEY, or connect via "
            "`python -m claimcheck.mcp_server`."
        )
    text, who = ask_model(
        prompt,
        provider=chosen,
        model=model or "",
        url=url or "",
        api_key=api_key or "",
        poster=poster,
    )
    return _parse_llm_json(text), who


def propose_with_llm(
    root: Path | str,
    *,
    provider: str | None = None,
    model: str | None = None,
    url: str | None = None,
    api_key: str | None = None,
    overwrite: bool = False,
    poster: Any = None,
) -> dict[str, Any]:
    """Ask a language model about every open question that has no answer yet.

    Each answer is written down as it arrives, so that a failure loses none.

    Parameters
    ----------
    root
        The project folder.
    provider, model, url, api_key, poster
        As for `call_llm`.
    overwrite
        Whether to ask about the questions with an answer too, and replace it.

    Returns
    -------
    dict
        The content of `results/proposals.json`.

    Raises
    ------
    RuntimeError
        If no model is set up, or if no answer comes back. The message says how many answers were saved before that.
    """
    root = Path(root).resolve()
    doc = refresh_questions(root)
    saved = 0
    try:
        for q in doc["questions"]:
            if q.get("answer") is not None and not overwrite:
                continue
            parsed, who = call_llm(
                _prompt_for(doc["project"], q),
                provider=provider,
                model=model,
                url=url,
                api_key=api_key,
                poster=poster,
            )
            record_answer(root, q["id"], **parsed, answered_by=who, rebuild_dashboard=False)
            saved += 1
    # A KeyError means that a new run has settled a question in the meantime.
    except (RuntimeError, KeyError) as exc:
        raise RuntimeError(f"{exc}\n{saved} answer(s) were saved before this. Run it again for the rest.") from None
    # The dashboard shows what was saved, also after a failure.
    finally:
        _build_dashboard(root)
    return json.loads((root / "results" / "proposals.json").read_text(encoding="utf-8"))


@command
def main(argv: list[str] | None = None) -> int:
    """List the questions, write down an answer to one, or ask a language model about those without an answer."""
    ap = argparse.ArgumentParser(
        prog="python -m claimcheck.propose",
        description="Extract open questions from claimcheck results and propose experiments.",
    )
    ap.add_argument("root", type=Path, help="experiment directory containing results/claims.json")
    ap.add_argument(
        "--llm",
        action="store_true",
        help="ask the configured LLM backend to answer unanswered questions",
    )
    ap.add_argument("--provider", choices=tuple(DEFAULT_ENDPOINTS), help="LLM provider override")
    ap.add_argument("--model", help="LLM model override")
    ap.add_argument("--url", help="custom OpenAI-compatible or provider endpoint URL")
    ap.add_argument("--overwrite", action="store_true", help="re-answer questions that already have answers")
    ap.add_argument("--answer", metavar="QUESTION_ID", help="record an answer beside QUESTION_ID")
    ap.add_argument("--experiment", default="", help="proposed experiment text (with --answer)")
    ap.add_argument("--claim-toml", default="", help="candidate [[relationships]] TOML block (with --answer)")
    ap.add_argument("--cost", default="", help="expected compute/time cost (with --answer)")
    ap.add_argument("--by", default="operator", help="who wrote the answer (with --answer)")
    ap.add_argument("--json", action="store_true", help="print proposals JSON to stdout")
    a = ap.parse_args(argv)

    if a.answer:
        if not a.experiment:
            ap.error("--experiment is required with --answer")
        try:
            row = record_answer(
                a.root,
                a.answer,
                a.experiment,
                next_claim_toml=a.claim_toml,
                expected_cost=a.cost,
                answered_by=a.by,
            )
        except KeyError as exc:
            ap.error(exc.args[0])
        out_msg = (
            json.dumps(row, indent=2) if a.json else f"answered {row['id']} in {a.root / 'results' / 'proposals.json'}"
        )
        print(out_msg)
        return 0

    if a.llm:
        try:
            doc = propose_with_llm(a.root, provider=a.provider, model=a.model, url=a.url, overwrite=a.overwrite)
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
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
