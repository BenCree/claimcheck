# What every project does once its data are there: judge the claims, and write what follows from the verdicts.
#
# A project includes these rules in its own Snakefile and does not copy them:
#
#     from claimcheck.workflow import RULES
#     include: RULES
#
#     check_claims   judges the claims, draws them, and makes the page   results/claims.json
#     belief         says what else is in doubt if a claim is refuted    results/belief.json
#     croissant      describes the data for other programs               results/croissant.json
#     graph          the claims and what they rest on, as a graph (RDF)  results/graph.ttl
#     dcat           writes an entry for a data catalogue                results/dcat.ttl
#
# A rule that reads the data has every declared data file as an input. When a job is done, Snakemake keeps a checksum
# of its inputs (of files up to 1 MB) and none of its outputs. That is how Snakemake and `claimcheck.grading` notice
# that a result no longer fits its data. The list of files comes from `context.toml`, so a new dataset counts as soon
# as you declare it.

import os as _os
import shutil as _shutil
import subprocess as _subprocess
import sys as _sys
from pathlib import Path as _Path

import claimcheck.workflow as _cw
from claimcheck.exceptions import ProjectError as _ProjectError
from claimcheck.grading import run_record as _run_record
from claimcheck.workflow import declared_files as _declared_files

#: The folder of the project, which is the one with the main Snakefile. `workflow.current_basedir` would be the folder
#: of this file, inside the package.
_PROJECT = _Path(workflow.basedir)

#: The folder of a checkout. The commands below get it as PYTHONPATH, because the Python that runs them may not know
#: it. It is None if claimcheck is installed. Then the commands find it by themselves.
_CLAIMCHECK = _cw.checkout()

# The Python that runs the commands below. The one that runs Snakemake can lack `rdflib`, which `graph` and `dcat`
# need. If claimcheck is a checkout, `interpreter` then looks for a better one nearby. You can also name one yourself:
# in the environment variable CLAIMCHECK_PY, or as `PY` in the Snakefile, above the include. If claimcheck is
# installed, that one needs it too, in the same version.
#
# The variable has to come first. A Snakefile may have a `PY` for its own rules, and that can be an older Python.
# claimcheck does not run on it, because `tomllib`, which reads `context.toml`, came with Python 3.11. Another `PY`
# would be no way out: it changes the project's own commands, and Snakemake then makes their finished files again.
_PY = str(_os.environ.get("CLAIMCHECK_PY") or globals().get("PY") or _cw.interpreter())

# What every command begins with. A path needs quotes if it has a space in it. But a `PY` can also be several words,
# such as `nice python`, and those must not get any.
_RUN = _cw.quoted(_PY) if _shutil.which(_PY) else _PY
if _CLAIMCHECK:
    _RUN = f"PYTHONPATH={_cw.quoted(_CLAIMCHECK)} {_RUN}"

# Without claimcheck every command would fail, and then the old verdicts are lost: Snakemake deletes them before it
# starts the job that makes new ones. So try it first, with `shell`, which also starts the commands. It only knows a
# `shell.prefix` that stands above the include.
if not _CLAIMCHECK:
    try:
        shell(f'({_RUN} -c "import claimcheck.relate") > /dev/null')
    except _subprocess.CalledProcessError:
        raise _ProjectError(
            f"{_PY} cannot import claimcheck. Install it there too, or let CLAIMCHECK_PY name a Python that has it. "
            "If it needs the `shell.prefix` of the Snakefile, put that above the include."
        ) from None


def claimcheck_triples(wildcards):
    """The graph and the catalogue entry if `_PY` has the package `rdflib`, which both need, and otherwise nothing.

    The `rule all` of a new project asks for these, so that its first run does not fail because of a package that
    nobody installed.
    """
    return ["results/graph.ttl", "results/dcat.ttl"] if _cw.can_import(_PY, "rdflib") else []


#: The declared data files. The paths stay relative to the project, as `context.toml` writes them, because Snakemake
#: compares names as they are written. With a full path it would not see that a rule of the project makes
#: `data/x.csv`, and it would stop with a MissingInputException as long as the file is not there.
CLAIMCHECK_DATA = list(_declared_files(_PROJECT))


def _declaration(output):
    """`context.toml` as an input of the rule that writes `output`.

    Normally the time of the file does not count, because `params` holds a digest of the fields that do. But a fresh
    clone has results and no record of the run that made them, so there is no older digest to compare with. There the
    time has to count, or an edited claim would keep its old verdict.
    """
    path = _PROJECT / "context.toml"
    return ancient(path) if _run_record(_PROJECT, output) else path


rule check_claims:
    """Recompute every registered claim and return a verdict for each.

    The number is computed again from the data files, with an interval. If the
    claimed value lies inside the interval, the claim agrees with the data. If it
    lies outside, the claim is refuted. If the interval is too wide to tell, or
    something is missing, the answer is `unverifiable`, which is never a pass.
    A claim can also give a range. It agrees if the whole interval lies inside
    that range, and is refuted if the whole interval lies outside.
    """
    input:
        data=CLAIMCHECK_DATA,
        # The time at which `context.toml` was saved does not count, because then a new note would be enough to judge
        # every claim again. What counts is the code under `params`. `_declaration` explains the one exception.
        context=_declaration("results/claims.json"),
    output:
        "results/claims.json",
    params:
        # The command below does not use this, and still it has to stay. Snakemake keeps it with the verdicts and
        # runs the rule again when it changes. Without it you could edit a claimed value and keep the old verdict.
        # `verdict_digest` says which changes count.
        verdict_fields=_cw.verdict_digest(_PROJECT),
    # A Snakefile can name one container for all its rules. These rules look for their Python outside of it, so each of
    # them says that it runs there.
    container:
        None
    # The command does six things, one after the other.
    #
    # 1. `validate` looks for mistakes in `context.toml`, and stops the rule if it finds an error, such as a column
    #    that is not in the data. Without it `relate` would answer `unverifiable` to such a claim, and that looks as if
    #    the data had been asked. It lets pass what `COLUMN_BASELINE` allows, and a data file that is yet to be made.
    # 2. `relate` computes the claims and writes the verdicts.
    # 3. `figures` draws each claim.
    # 4. `scrutiny` warns about a claim that could not have failed, a control that was refuted, and a number in the
    #    texts of the project that contradicts a verdict.
    # 5. `propose` lists the questions that are still open.
    # 6. `dashboard` makes the page. It opens in a browser only if CLAIMCHECK_OPEN_DASHBOARD is 1.
    #
    # Snakemake deletes the outputs of a job that fails, and here these are the verdicts. So steps 3 to 6 only print a
    # warning when they fail. `relate` ends with an error if one claim has a mistake in it, but by then it has written
    # the verdicts of all of them. That is why `test -s` looks whether the file is there. It cannot be an old one,
    # because Snakemake removes the old outputs before a job starts.
    #
    # The figures are not declared as an output. A project may have a rule of its own that makes `figures/claims`, and
    # Snakemake does not accept two rules for the same output.
    #
    # On the braces: Python fills in this text first and Snakemake second, and each of them turns a doubled brace into
    # a single one. So `{{output}}` is left for Snakemake to fill in, and four braces leave one for the shell.
    shell:
        f"{_RUN} -m claimcheck.validate . --check --baseline {_cw.quoted(_cw.COLUMN_BASELINE)} && "
        f"({_RUN} -m claimcheck.relate . {{output}} || test -s {{output}}) && "
        f"({_RUN} -m claimcheck.figures . figures/claims || "
        f"echo 'WARNING: claimcheck.figures failed; results/claims.json is written, figures/claims is not' >&2) && "
        f"({_RUN} -m claimcheck.scrutiny . || "
        f"echo 'WARNING: claimcheck.scrutiny failed; the verdicts stand unscrutinised' >&2) && "
        f"({_RUN} -m claimcheck.propose . || "
        f"echo 'WARNING: claimcheck.propose failed; results/claims.json is written' >&2) && "
        f"(_open_flag=''; [ \"${{{{CLAIMCHECK_OPEN_DASHBOARD:-0}}}}\" = '1' ] && _open_flag='--open'; "
        f"{_RUN} -m claimcheck.dashboard . results/dashboard.html $_open_flag || "
        f"echo 'WARNING: claimcheck.dashboard failed; results/claims.json is written' >&2)"


rule belief:
    """What else is in doubt once something has been refuted.

    This needs the verdicts, because a belief can take its status from the
    verdict of a claim.
    """
    input:
        claims="results/claims.json",
        context=_declaration("results/belief.json"),
    params:
        # Like `verdict_fields` above, but here everything in `context.toml` counts. This rule and the three below
        # write titles, notes and beliefs into their files, so a new one has to get there.
        declared=_cw.declaration_digest(_PROJECT),
    output:
        "results/belief.json",
    container:
        None
    # The open questions and the page are made again, because now they can show the beliefs too. If that fails, it is
    # a warning, as above.
    shell:
        f"{_RUN} -m claimcheck.belief . {{output}} && "
        f"({_RUN} -m claimcheck.propose . || "
        f"echo 'WARNING: claimcheck.propose failed; results/belief.json is written' >&2) && "
        f"({_RUN} -m claimcheck.dashboard . results/dashboard.html || "
        f"echo 'WARNING: claimcheck.dashboard failed; results/belief.json is written' >&2)"


rule croissant:
    """The data, in the format a machine outside this repository can read.

    The format is Croissant, a standard of MLCommons for describing datasets.
    The graph is made from this file.
    """
    input:
        data=CLAIMCHECK_DATA,
        claims="results/claims.json",
        context=_declaration("results/croissant.json"),
    params:
        declared=_cw.declaration_digest(_PROJECT),
    output:
        "results/croissant.json",
    container:
        None
    shell:
        f"{_RUN} -m claimcheck.croissant . {{output}}"


rule graph:
    """The claims and their provenance as RDF.

    When the graph is written, a program of yours can run, for example one that
    renews a web page with all your results. It is the file that the environment
    variable CLAIMCHECK_AFTER_RESULT names, or else
    ~/.config/claimcheck/after_result. Without such a file, or if it is not
    executable, nothing happens. The program starts in the folder of the project,
    and gets that folder as its argument. If it fails you see a message, and the
    graph stays.
    """
    input:
        croissant="results/croissant.json",
        claims="results/claims.json",
        context=_declaration("results/graph.ttl"),
    params:
        declared=_cw.declaration_digest(_PROJECT),
    output:
        "results/graph.ttl",
    container:
        None
    shell:
        f"{_RUN} -m claimcheck.graph . {{output}} && "
        f"({_RUN} -m claimcheck.dashboard . results/dashboard.html || "
        f"echo 'WARNING: claimcheck.dashboard failed; results/graph.ttl is written' >&2) && "
        # The hook is the program that the text above speaks of. It is for somebody with many projects who wants to do
        # one thing after every result, and does not want to put it into each Snakefile. These lines have no `f` in
        # front, so only Snakemake fills them in, and a brace for the shell is doubled once.
        '_hook="${{CLAIMCHECK_AFTER_RESULT:-$HOME/.config/claimcheck/after_result}}"; '
        'if [ -x "$_hook" ]; then '
        '  echo "after-result hook: $_hook"; '
        '  "$_hook" "$PWD" '
        '    || echo "after-result hook failed (exit $?); the graph above is written and valid"; '
        "fi"


rule dcat:
    """The catalogue record. Adding a format is a rule and a name: `emit` looks
    the name up in a list, and other packages can add theirs to it. So a new
    format needs a rule like this one, and no change to claimcheck."""
    input:
        data=CLAIMCHECK_DATA,
        claims="results/claims.json",
        context=_declaration("results/dcat.ttl"),
    params:
        declared=_cw.declaration_digest(_PROJECT),
    output:
        "results/dcat.ttl",
    container:
        None
    shell:
        f"{_RUN} -m claimcheck.emit dcat . {{output}}"


#: The main file of each rule above, for a `rule all` that asks for all of them. `results/belief.json` needs a
#: `[belief]` table in `context.toml`, and the last two need the package `rdflib`. That is why the `rule all` of a new
#: project does not use this list.
CLAIMCHECK_OUTPUTS = [
    "results/claims.json",
    "results/belief.json",
    "results/croissant.json",
    "results/graph.ttl",
    "results/dcat.ttl",
]

