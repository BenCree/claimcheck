"""Run the best-practice checks on a project.

    python -m claimcheck.bestpractices --root my_project
    python -m claimcheck.bestpractices --severity must    # only what has to be right
    python -m claimcheck.bestpractices --paper alchemical
    python -m claimcheck.bestpractices --list             # every check, its limit and the files it reads
    python -m claimcheck.bestpractices --selftest         # show that the runner tells the four answers apart

The exit status is 1 if a `must` check fails, and 0 otherwise. A `should` or a `consider` is advice: it is
printed and stops nothing.

`python -m claimcheck.relate` asks the checks on simulations too, and warns about each one that fails.
"""

from __future__ import annotations

import argparse
import importlib
import pkgutil
import sys
import threading
from pathlib import Path
from types import ModuleType

from claimcheck import bestpractices
from claimcheck._io import command
from claimcheck.bestpractices import BEST_PRACTICE, FAIL, NA, PASS, UNTESTABLE, Check, Context, Result
from claimcheck.exceptions import ProjectError

SEVERITIES = ("must", "should", "consider")
MARK = {PASS: "  ok  ", FAIL: " FAIL ", UNTESTABLE: " untst", NA: "  n/a "}
LINE = "=" * 78

#: What `relate` spends on the checks: 10 seconds, and no file of more than 20 MB. Such a table usually takes 0.5 GB of
#: memory, and up to 1.4 GB if its rows are very short. Both limits are our own choice.
MAX_SECONDS = 10
MAX_BYTES = 20_000_000


def load_modules(only: str | None = None) -> list[ModuleType]:
    """The module of each paper, or only the one that was asked for."""
    # Names with an underscore are helpers, not papers.
    names = [m.name for m in pkgutil.iter_modules(bestpractices.__path__) if not m.name.startswith("_")]
    if only and only not in names:
        raise ProjectError(f"no paper named {only!r}. There are: {', '.join(names)}")
    return [importlib.import_module(f"claimcheck.bestpractices.{name}") for name in names if only in (None, name)]


def ask(check: Check, project: Context) -> Result:
    """The answer of one check. If it breaks on an unexpected file, that is no answer, and the others still run."""
    try:
        return check.fn(project)
    except Exception as error:
        return Result(UNTESTABLE, f"the check itself failed with {type(error).__name__}: {str(error)[:70]}")


def failed_checks(root: Path | str, seconds: float = MAX_SECONDS) -> tuple[list[dict[str, str]], bool]:
    """The checks on simulations that fail, as warnings for `results/claims.json`.

    The checks on AI agents are not among them. They judge a finished project, and would be wrong in the middle of a
    run.

    Returns
    -------
    tuple
        The warnings, and whether the time was enough to ask every check.
    """
    project = Context(root=Path(root).resolve(), max_bytes=MAX_BYTES)
    modules = [module for module in load_modules() if module.PAPER.slug != "multi_agent_research"]
    found: list[dict[str, str]] = []

    def ask_all() -> None:
        for module in modules:
            for check in module.CHECKS:
                result = ask(check, project)
                if result.status == FAIL:
                    why = f"{check.question} No: {result.detail}. From {module.PAPER.title}, {check.section}"
                    why += "" if check.severity == "must" else ". This one is only advice"
                    found.append(dict(code=BEST_PRACTICE, claim=check.id, why=why))

    # A project can have a million files, or lie on a slow drive. The thread only reads, so when the time is up it can
    # be left alone. The program does not wait for it at its end.
    thread = threading.Thread(target=ask_all, daemon=True)
    thread.start()
    thread.join(seconds)
    # Ask first. The other way round, a warning that comes in between would be missing without a word.
    all_asked = not thread.is_alive()
    return list(found), all_asked


def print_list(modules: list[ModuleType]) -> None:
    """Every check with the paper it comes from and the files it reads."""
    for module in modules:
        paper = module.PAPER
        print(f"\n{paper.slug} — {paper.title}")
        print(f"  {paper.authors} ({paper.year}), {paper.url}")
        weights = [check.severity for check in module.CHECKS]
        print(f"  {len(weights)} checks (" + ", ".join(f"{weights.count(s)} {s}" for s in SEVERITIES) + ")")
        for check in module.CHECKS:
            print(f"  {check.id:<9} {check.severity:<9} {check.question}")
            print(f"  {'':<19} {check.section}. Reads {check.measures}")


def selftest() -> int:
    """Show that each answer comes out as it went in, and that only a failed `must` counts as a failure."""

    def always(answer: Result) -> Check:
        return Check("t", "q", "must", "§0", lambda project: answer)

    good = True
    answers = [Result(PASS, "made up"), Result(FAIL, "made up"), Result(UNTESTABLE, "made up"), Result(NA, "made up")]
    for answer in answers:
        came_out = ask(always(answer), Context())
        print(f"  {answer.status:<10} -> {'ok' if came_out is answer else 'BROKEN'}")
        good &= came_out is answer
    try:
        Result(NA, "")
        print("  N/A without a reason was accepted -> BROKEN")
        good = False
    except ValueError:
        print("  N/A without a reason is refused -> ok")
    print("SELFTEST", "PASS" if good else "FAIL")
    return 0 if good else 1


def run(modules: list[ModuleType], project: Context, severity: str | None, verbose: bool) -> int:
    """Ask every check, print the answers and a summary, and say with the exit status whether a `must` failed."""
    count = dict.fromkeys(MARK, 0)
    failed = []
    for module in modules:
        paper = module.PAPER
        print(f"\n{LINE}\n{paper.slug} — {paper.title}\n{paper.url}\n{LINE}")
        # The most important ones first.
        for check in sorted(module.CHECKS, key=lambda c: (SEVERITIES.index(c.severity), c.id)):
            if severity and check.severity != severity:
                continue
            result = ask(check, project)
            count[result.status] += 1
            if result.status == FAIL and check.severity == "must":
                failed.append((paper.slug, check))
            print(f" [{MARK[result.status]}] {check.severity:<8} {check.id:<10} {check.question}")
            print(f"            -> {result.detail}")
            if verbose and result.evidence:
                print(f"            evidence: {result.evidence}")
            print(f"            {check.section}")

    print(f"\n{LINE}\nSUMMARY over {len(modules)} paper(s), {sum(count.values())} checks")
    print("  " + " · ".join(f"{status} {number}" for status, number in count.items()))
    if count[UNTESTABLE]:
        print(f"  NOTE: {count[UNTESTABLE]} untestable — these are NOT passes.")
    if not failed:
        print("\n  No must-level failures.")
        return 0
    print(f"\n  {len(failed)} MUST-level failure(s):")
    for slug, check in failed:
        print(f"    {slug}/{check.id} ({check.section}) — {check.question}")
    return 1


@command
def main(argv: list[str] | None = None) -> int:
    """Read the options, run the checks and print the answers. Returns 1 if a `must` check failed."""
    parser = argparse.ArgumentParser(
        prog="python -m claimcheck.bestpractices",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--root", type=Path, default=Path(), help="the project to check (default: this folder)")
    parser.add_argument("--paper", help="only the checks from one paper, by its name in --list")
    parser.add_argument("--severity", choices=SEVERITIES, help="only the checks of one weight")
    parser.add_argument("--list", action="store_true", help="show the checks and stop")
    parser.add_argument("--selftest", action="store_true", help="test the runner itself and stop")
    parser.add_argument("--verbose", "-v", action="store_true", help="also show what each answer rests on")
    args = parser.parse_args(argv)

    if args.selftest:
        return selftest()
    modules = load_modules(args.paper)
    if args.list:
        print_list(modules)
        return 0
    if not args.root.is_dir():
        raise ProjectError(f"there is no folder {args.root}")
    project = Context(root=args.root.resolve())
    # A paper can say which projects it is about. Asked for by name, it is always run.
    if not args.paper:
        modules = [m for m in modules if not hasattr(m, "applies") or m.applies(project)]
    return run(modules, project, args.severity, args.verbose)


if __name__ == "__main__":
    sys.exit(main())
