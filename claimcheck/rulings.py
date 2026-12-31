"""Decisions that a person has made, and a check that no open question asks for one of them again.

Data cannot settle every question. Somebody has to decide which protonation tool to use, or which licence the inputs
have, and then it stays decided. If nobody can find the decision, the question comes up again. So a project can keep
its decisions in one file, the register, and compare its open questions with them.

    python -m claimcheck.rulings rulings.toml                             # list the decisions
    python -m claimcheck.rulings rulings.toml --open open.toml            # which open questions are already answered?
    python -m claimcheck.rulings rulings.toml --open open.toml --check    # the same, with exit status 1 if one is

A decision in the register looks like this made-up one:

    [[rulings]]
    id = "R-protonation-tool"
    date = "YYYY-MM-DD"                      # when it was decided
    question = "Which protonation tool do we use?"
    ruling = "dimorphite-dl, at pH 7.4."
    quote = "it stays, at pH 7.4"            # their own words, if there are any
    decided_by = "project owner"
    answers = ["D-protonation"]              # the ids of the open questions that it settles
    status = "superseded"                    # or "standing", which is meant if there is no status
    superseded_by = "R-protonation-tool-2"

The open questions are in a list called `decisions`, `questions` or `open`, each with an `id` and a `question`.

A question counts as answered if a decision names it under `answers`, or if it names the decision under `settled_by`.
The same question in other words can only be guessed at, so that gives a warning and never changes the exit status. A
superseded decision answers nothing.
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path
from typing import TextIO

from claimcheck.exceptions import RegisterError

#: Two questions are similar if at least this share of the words of the shorter one is in the other. There is no source
#: for the number. It was chosen by hand, and only a warning depends on it.
SIMILAR = 0.6

#: Words that are in almost any question, so they do not tell whether two questions are the same.
STOPWORDS = frozenset(
    """
a an and are as at be been but by can do does for from had has have how if in
into is it its not of on or our should so than that the their then there these
this to was we were what when where which who why will with would
""".split()
)


def _words(text: str | None) -> set[str]:
    """The words of a text that carry its meaning: longer than two letters, and not in `STOPWORDS`."""
    return {w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if w not in STOPWORDS and len(w) > 2}


def similarity(a: str, b: str) -> float:
    """The share of the words of the shorter question that are in the other one, from 0 to 1.

    This is crude, but it only has to point a person at two questions that may be the same.
    """
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / min(len(wa), len(wb))


def _read(path: Path) -> dict:
    """What a TOML file says. One that is not valid ends in a `RegisterError` that names it."""
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise RegisterError(f"{path}: {exc}") from exc


def load(path: Path | str) -> list[dict]:
    """Read the register, and refuse one that is not complete.

    A file that is not there is an error, because an empty list would mean that nothing was ever decided.
    """
    path = Path(path)
    if not path.is_file():
        raise RegisterError(f"no register at {path}")
    rulings = _read(path).get("rulings")
    if not isinstance(rulings, list):
        raise RegisterError(f"{path}: no [[rulings]] blocks")
    # Every decision needs an id of its own, a question, an answer and a date.
    seen = {}
    for i, r in enumerate(rulings):
        rid = r.get("id")
        if not rid:
            raise RegisterError(f"{path}: ruling {i} has no id")
        if rid in seen:
            raise RegisterError(f"{path}: two rulings share the id {rid!r}")
        seen[rid] = True
        for key in ("question", "ruling", "date"):
            if not r.get(key):
                raise RegisterError(f"{path}: ruling {rid!r} has no {key}")
        status = r.get("status", "standing")
        if status not in ("standing", "superseded"):
            raise RegisterError(
                f"{path}: ruling {rid!r} has status {status!r}, which is neither 'standing' nor 'superseded'"
            )
        if status == "superseded" and not r.get("superseded_by"):
            raise RegisterError(f"{path}: ruling {rid!r} is superseded by nothing named")
    # What replaced a decision has to be in the register too. It may stand further down, so this needs a second look.
    for r in rulings:
        by = r.get("superseded_by")
        if by and by not in seen:
            raise RegisterError(f"{path}: ruling {r['id']!r} names superseded_by={by!r}, which is not in the register")
    return rulings


def standing(rulings: list[dict]) -> list[dict]:
    """The decisions that still hold."""
    return [r for r in rulings if r.get("status", "standing") == "standing"]


def load_open(path: Path | str) -> list[dict]:
    """Read the open questions: the list called `decisions`, or else `questions`, or else `open`.

    If the file has no list at all, no question is open. A list with another name is an error, because its questions
    would not be compared.
    """
    path = Path(path)
    if not path.is_file():
        raise RegisterError(f"no open-questions file at {path}")
    doc = _read(path)
    for key in ("decisions", "questions", "open"):
        if isinstance(doc.get(key), list):
            return [d for d in doc[key] if isinstance(d, dict)]
    for key, value in doc.items():
        if isinstance(value, list):
            raise RegisterError(f"{path}: the list {key!r} has to be called `decisions`, `questions` or `open`")
    return []


def check(
    rulings: list[dict], open_questions: list[dict]
) -> tuple[list[tuple[dict, dict]], list[tuple[dict, dict, float]]]:
    """Compare the open questions with the decisions that still hold.

    Returns the questions that are answered, each with its decision, and then those that only look similar, each with a
    decision and the share of words they have in common.
    """
    live = standing(rulings)
    by_id = {r["id"]: r for r in live}
    answers: dict[str, dict] = {}
    for r in live:
        for qid in r.get("answers", []) or []:
            answers.setdefault(qid, r)

    settled, similar = [], []
    for q in open_questions:
        qid, text = q.get("id", ""), q.get("question", "")
        # Either side can name the other: the decision the question, or the question the decision.
        hit = answers.get(qid)
        named = q.get("settled_by")
        if hit is None and named and named in by_id:
            hit = by_id[named]
        if hit is not None:
            settled.append((q, hit))
            continue
        # Otherwise look for one with much the same words. The first will do, because a person has to read it anyway.
        for r in live:
            s = similarity(text, r.get("question", ""))
            if s >= SIMILAR:
                similar.append((q, r, s))
                break
    return settled, similar


def report(
    rulings: list[dict], open_questions: list[dict], out: TextIO | None = None
) -> tuple[list[tuple[dict, dict]], list[tuple[dict, dict, float]]]:
    """Print what `check` found, and return it."""
    # As a default of the argument, sys.stdout would be fixed when the module is loaded. Text that is redirected later
    # would then go to the wrong place.
    out = sys.stdout if out is None else out
    settled, similar = check(rulings, open_questions)
    for q, r in settled:
        print(f"SETTLED  {q.get('id', '?')}: {q.get('question', '')}", file=out)
        print(f"         already ruled {r['date']} by {r.get('decided_by', '?')}: {r['ruling']}", file=out)
        if r.get("quote"):
            print(f'         their words: "{r["quote"]}"', file=out)
        print(f"         ruling {r['id']}. Strike the question or say what is distinct about it.", file=out)
    for q, r, s in similar:
        print(
            f"WARNING  {q.get('id', '?')} resembles ruling {r['id']} ({s:.2f} of its words): {r['ruling']}", file=out
        )
        print("         Not enforced. Read both and decide whether it is the same question.", file=out)
    if not settled and not similar:
        print(f"ok: {len(open_questions)} open question(s), none already ruled on", file=out)
    return settled, similar


def main(argv: list[str] | None = None) -> int:
    """List the decisions, or compare the open questions with them, and return the exit status."""
    ap = argparse.ArgumentParser(
        prog="python -m claimcheck.rulings",
        description="The register of decisions already made, and the check that no open question re-asks one.",
    )
    ap.add_argument("register", help="TOML file of [[rulings]]")
    ap.add_argument("--open", dest="open_path", help="TOML file of open [[decisions]] to check against it")
    ap.add_argument("--check", action="store_true", help="exit 1 if an open question is already ruled on")
    args = ap.parse_args(argv)

    # A register that cannot be read gives 2, because 1 means that a question is already answered.
    try:
        rulings = load(args.register)
    except RegisterError as exc:
        print(f"register error: {exc}", file=sys.stderr)
        return 2

    # With no questions to compare, list the decisions, the latest first.
    if not args.open_path:
        live = standing(rulings)
        print(f"{len(live)} standing ruling(s), {len(rulings) - len(live)} superseded, in {args.register}")
        for r in sorted(live, key=lambda r: r["date"], reverse=True):
            print(f"\n{r['id']}  ({r['date']}, {r.get('decided_by', '?')})")
            print(f"  Q: {r['question']}")
            print(f"  A: {r['ruling']}")
            if r.get("quote"):
                print(f'  "{r["quote"]}"')
            if r.get("answers"):
                print(f"  settles: {', '.join(r['answers'])}")
        return 0

    try:
        open_questions = load_open(args.open_path)
    except RegisterError as exc:
        print(f"open-questions error: {exc}", file=sys.stderr)
        return 2
    settled, _ = report(rulings, open_questions)
    return 1 if (settled and args.check) else 0


if __name__ == "__main__":
    raise SystemExit(main())
