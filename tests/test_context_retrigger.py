"""An edited claim has to be judged again, and an edited note must not cause that.

Judging a large project can take long and people add notes all the time. So the rule `check_claims` goes by the time of
`context.toml` only when no earlier run is on record. Otherwise it compares a digest, a short fingerprint of the fields
that a verdict depends on.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from _snakemake import snakemake_cmd, why_not

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from claimcheck import grading  # noqa: E402
from claimcheck.workflow import (  # noqa: E402
    NON_VERDICT_SECTIONS,
    PROSE_KEYS,
    RULES,
    declared_files,
    verdict_digest,
)

# ── a small project ──────────────────────────────────────────────────────────
# b is twice a, so the rank correlation is exactly 1 and a claimed 1.0 agrees.

CONTEXT = """
[project]
name = "context_retrigger_fixture"
title = "Does editing a claimed value re-adjudicate the claim?"

[[datasets]]
id = "runs"
origin = "computed"
level = "test_case"
files = ["data/rows.csv"]
title = "Twenty-four rows in six batches"

[[variables]]
dataset = "runs"
name = "a"
unit = "1"
description = "The monotone column."

[[variables]]
dataset = "runs"
name = "b"
unit = "1"
description = "Twice a, so the rank correlation is exactly 1."

[[variables]]
dataset = "runs"
name = "batch"
unit = "1"

[[relationships]]
id = "R1_b_tracks_a"
x = "runs.a"
y = "runs.b"
kind = "correlation"
method = "spearman"
claimed = 1.0
resampling_unit = "batch"
[relationships.evidence]
source = "b is 2a, so the ranks agree exactly and the claim must hold."
note = "FIRST NOTE."
"""

ROWS = "\n".join(["a,b,batch", *(f"{i},{2 * i},batch{i % 6}" for i in range(24))]) + "\n"

SNAKEFILE = """
import sys
sys.path.insert(0, {repo!r})

include: {rules!r}


rule all:
    input:
        "results/claims.json",
"""


def _project(tmp_path: Path, rules: str) -> Path:
    """Write the project, with `rules` as the file of rules that its Snakefile takes in."""
    proj = tmp_path / "fixture"
    (proj / "data").mkdir(parents=True)
    (proj / "context.toml").write_text(CONTEXT.lstrip())
    (proj / "data" / "rows.csv").write_text(ROWS)
    (proj / "Snakefile").write_text(SNAKEFILE.format(repo=str(REPO), rules=rules).lstrip())
    return proj


def _snakemake(proj: Path, *extra) -> subprocess.CompletedProcess:
    """Run Snakemake in the project. `CLAIMCHECK_PY` is set, because the rules would otherwise look for a Python that
    has rdflib and mlcroissant, and trying one after the other is slow."""
    return subprocess.run(
        [*snakemake_cmd(), "-c1", "results/claims.json", *extra],
        capture_output=True,
        text=True,
        cwd=str(proj),
        env={**os.environ, "PYTHONPATH": str(REPO), "CLAIMCHECK_PY": sys.executable},
    )


def _planned(proj: Path) -> str:
    """The list of jobs from a dry run. Snakemake ends without an error also when it does nothing, so a job that is
    missing shows only here."""
    r = _snakemake(proj, "-n")
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
    return r.stdout


def _edit(proj: Path, old: str, new: str) -> None:
    text = (proj / "context.toml").read_text()
    assert old in text, old
    (proj / "context.toml").write_text(text.replace(old, new))


def _verdict(proj: Path) -> tuple[str, str, bytes]:
    """The verdict, the digest of the `context.toml` that it was judged from, and the bytes of the file with the
    verdicts."""
    doc = json.loads((proj / "results" / "claims.json").read_text())
    row = next(r for r in doc["relationships"] if r["id"] == "R1_b_tracks_a")
    return (row["verdict"], doc["context_sha256"], (proj / "results" / "claims.json").read_bytes())


# ── the rule and two wrong ones ──────────────────────────────────────────────
#: The two places in `claims.smk` that the wrong rules change. Everything else in them is the real file.
PINNED_PARAM = "verdict_fields=_cw.verdict_digest(_PROJECT),"
ANCIENT_CONTEXT = 'context=_declaration("results/claims.json"),'


def _mutant(tmp_path: Path, name: str) -> str:
    """A copy of `claims.smk` without the digest. `no_digest` then notices no edit of `context.toml`. `mtime_only` goes
    by the time of the file, so it notices every edit, also that of a note."""
    text = Path(RULES).read_text()
    assert PINNED_PARAM in text, "the params digest is gone from claims.smk"
    text = text.replace(PINNED_PARAM, 'verdict_fields="pinned",')
    if name == "mtime_only":
        assert text.count(ANCIENT_CONTEXT) == 1
        text = text.replace(ANCIENT_CONTEXT, 'context=_PROJECT / "context.toml",')
    out = tmp_path / f"claims_{name}.smk"
    out.write_text(text)
    return str(out)


# ── an edited note: no claim is judged again ─────────────────────────────────


def test_editing_an_evidence_note_does_not_re_adjudicate(tmp_path):
    """A note changes no number, so the file with the verdicts stays as it is."""
    if snakemake_cmd() is None:
        pytest.skip(why_not())
    proj = _project(tmp_path, RULES)
    assert _snakemake(proj).returncode == 0
    before = _verdict(proj)

    _edit(proj, "FIRST NOTE.", "A SECOND NOTE, three words longer than the first.")
    assert "check_claims" not in _planned(proj)
    _snakemake(proj)
    assert _verdict(proj) == before


def test_new_prose_reaches_the_files_that_describe_it_and_everything_stays_quotable(tmp_path):
    """People run the workflow, read the verdict and then write a note. The published descriptions have to take up the
    note without a new verdict, and `grading` must not ask for another run."""
    if snakemake_cmd() is None:
        pytest.skip(why_not())
    described = [f"results/{f}" for f in ("belief.json", "croissant.json", "graph.ttl", "dcat.ttl")]
    proj = _project(tmp_path, RULES)
    _edit(proj, "[project]", '[[belief.nodes]]\nid = "OLD_NODE"\nkind = "method"\n\n[project]')
    r = _snakemake(proj, *described)
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
    before = _verdict(proj)

    _edit(proj, "FIRST NOTE.", "A SECOND NOTE.")
    _edit(proj, "OLD_NODE", "NEW_NODE")
    _edit(proj, "Does editing a claimed value re-adjudicate the claim?", "NEW TITLE")
    r = _snakemake(proj, *described)
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
    assert _verdict(proj) == before, "prose must not judge a claim again"
    text = {f: (proj / f).read_text() for f in described}
    assert "NEW_NODE" in text["results/belief.json"]
    assert all("NEW TITLE" in text[f] for f in ("results/croissant.json", "results/dcat.ttl"))
    graded = grading.grade_all(proj, ["results/claims.json", *described])
    assert all(g.quotable for g in graded.values()), [g.render() for g in graded.values()]

    # A changed claim has not been judged yet, so nothing may be quoted.
    _edit(proj, "claimed = 1.0", "claimed = -1.0")
    graded = grading.grade_all(proj, ["results/claims.json", *described])
    assert not any(g.quotable for g in graded.values()), "a changed claim must still count"


def test_dropping_ancient_instead_would_re_adjudicate_on_that_note(tmp_path):
    """`ancient()` tells Snakemake to ignore the time of a file. Without it, every note would have all claims judged
    again."""
    if snakemake_cmd() is None:
        pytest.skip(why_not())
    proj = _project(tmp_path, _mutant(tmp_path, "mtime_only"))
    assert _snakemake(proj).returncode == 0
    _edit(proj, "FIRST NOTE.", "A SECOND NOTE, three words longer than the first.")
    assert "check_claims" in _planned(proj)


# ── an edited claim: it is judged again ──────────────────────────────────────


def test_editing_a_claimed_value_re_adjudicates_and_the_verdict_moves(tmp_path):
    """b is twice a, so a claimed 1.0 agrees and a claimed -1.0 is refuted."""
    if snakemake_cmd() is None:
        pytest.skip(why_not())
    proj = _project(tmp_path, RULES)
    assert _snakemake(proj).returncode == 0
    was_verdict, was_digest, was_bytes = _verdict(proj)
    assert was_verdict == "agrees", was_verdict

    _edit(proj, "claimed = 1.0", "claimed = -1.0")
    assert "check_claims" in _planned(proj)
    assert _snakemake(proj).returncode == 0
    now_verdict, now_digest, now_bytes = _verdict(proj)
    assert now_verdict == "refuted", now_verdict
    assert now_digest != was_digest
    assert now_bytes != was_bytes


def test_an_edited_claim_is_judged_in_a_clone_that_has_results_and_no_run_record(tmp_path):
    """People often commit their results, but not the folder with Snakemake's records. Then there is no old digest to
    compare with, and the time of the file decides."""
    if snakemake_cmd() is None:
        pytest.skip(why_not())
    proj = _project(tmp_path, RULES)
    assert _snakemake(proj).returncode == 0
    shutil.rmtree(proj / ".snakemake")
    assert "Nothing to be done" in _planned(proj)

    _edit(proj, "claimed = 1.0", "claimed = -1.0")
    assert _snakemake(proj).returncode == 0
    assert _verdict(proj)[0] == "refuted"


def test_without_the_digest_an_edited_claim_is_adjudicated_against_the_old_value(tmp_path):
    """The claim is changed to -1.0, nothing runs, and the file still says `agrees`. This is why the rule has the
    digest."""
    if snakemake_cmd() is None:
        pytest.skip(why_not())
    proj = _project(tmp_path, _mutant(tmp_path, "no_digest"))
    assert _snakemake(proj).returncode == 0
    was = _verdict(proj)

    _edit(proj, "claimed = 1.0", "claimed = -1.0")
    assert "check_claims" not in _planned(proj)
    assert _snakemake(proj).returncode == 0  # no error, and nothing was done
    assert _verdict(proj) == was
    assert was[0] == "agrees"  # although the claim now says -1.0


# ── the digest, field by field ───────────────────────────────────────────────


def _digest_of(tmp_path: Path, text: str) -> str:
    d = tmp_path / f"ctx{abs(hash(text))}"
    d.mkdir(exist_ok=True)  # the same text has the same folder
    (d / "context.toml").write_text(text)
    return verdict_digest(d)


@pytest.mark.parametrize(
    "old,new",
    [
        ("claimed = 1.0", "claimed = 0.9"),
        ("claimed = 1.0", "claimed_range = [0.9, 1.0]"),
        ('method = "spearman"', 'method = "kendall"'),
        ('kind = "correlation"', 'kind = "value"'),
        ('resampling_unit = "batch"', 'resampling_unit = "runs"'),
        ('x = "runs.a"', 'x = "runs.b"'),
        ('y = "runs.b"', 'y = "runs.a"'),
        # Every key counts that is not listed as prose, so the key of a method that is added later counts too.
        ("claimed = 1.0", 'claimed = 1.0\nbaseline = "runs.b"'),
        ("claimed = 1.0", "claimed = 1.0\ntie_tol = 1e-9"),
        ("claimed = 1.0", "claimed = 1.0\nalpha = 20.0"),
        ("claimed = 1.0", "claimed = 1.0\nsome_key_no_estimator_has_yet = 3"),
        # The tables of the project, its datasets and its variables, which a verdict reads as well.
        ('level = "test_case"', 'level = "reference"'),
        ('files = ["data/rows.csv"]', 'files = ["data/other.csv"]'),
        ('origin = "computed"', 'origin = "manual"'),
        ('name = "a"\nunit = "1"', 'name = "a"\nunit = "kcal/mol"'),
        ('name = "context_retrigger_fixture"', 'name = "renamed"'),
        # One more claim, and the style of the figures.
        (
            "[[relationships]]",
            '[[relationships]]\nid = "R0"\nx = "runs.a"\n'
            'y = "runs.b"\nkind = "correlation"\nmethod = "pearson"\n'
            "claimed = 1.0\n\n[[relationships]]",
        ),
        ('title = "Does editing a claimed value re-adjudicate the claim?"', 'figstyle = "styles/lab.mplstyle"'),
    ],
)
def test_the_digest_moves_when_a_verdict_field_moves(tmp_path, old, new):
    assert _digest_of(tmp_path, CONTEXT) != _digest_of(tmp_path, CONTEXT.replace(old, new, 1)), old


@pytest.mark.parametrize(
    "old,new",
    [
        ("FIRST NOTE.", "an entirely different note, written later"),
        ('title = "Twenty-four rows in six batches"', 'title = "Renamed dataset"'),
        ('description = "The monotone column."', 'description = "Rewritten."'),
        ('title = "Does editing a claimed value re-adjudicate the claim?"', 'title = "Retitled."'),
        # A comment, an empty line and another order of the keys mean nothing in TOML.
        ("[[relationships]]", "# a comment nobody computes from\n\n[[relationships]]"),
        ('kind = "correlation"\nmethod = "spearman"', 'method = "spearman"\nkind = "correlation"'),
    ],
)
def test_the_digest_holds_still_for_prose(tmp_path, old, new):
    assert _digest_of(tmp_path, CONTEXT) == _digest_of(tmp_path, CONTEXT.replace(old, new, 1)), old


def test_the_digest_carries_its_own_name_and_the_packages_hash_width():
    """The digest is kept in Snakemake's records, where a number without a name would tell nobody what it is."""
    d = verdict_digest(Path(RULES).parents[2] / "examples" / "energy_vs_affinity")
    name, _, hexdigits = d.partition(":")
    assert name == "context-verdict-fields"
    assert len(hexdigits) == 16 and int(hexdigits, 16) >= 0


def test_a_date_in_the_declaration_does_not_raise(tmp_path):
    """A date without quotes is a type of its own in TOML, and `json.dumps` refuses it unless it is told what to do
    with it."""
    text = CONTEXT.replace('origin = "computed"', 'origin = "manual"\nretrieved = 2026-08-15')
    assert _digest_of(tmp_path, text)


def test_belief_and_jobs_are_the_only_tables_outside_the_digest(tmp_path):
    """No verdict is computed from these two. If they counted, a new name in the belief graph would have every claim
    judged again."""
    assert set(NON_VERDICT_SECTIONS) == {"belief", "jobs"}
    for text in (CONTEXT + '\n[belief.rests_on]\nruns = "a_node"\n', CONTEXT + '\n[jobs]\nrecords = "jobs.jsonl"\n'):
        assert _digest_of(tmp_path, CONTEXT) == _digest_of(tmp_path, text)


def test_a_table_this_package_does_not_read_is_digested_anyway(tmp_path):
    """The code lists the tables that do not count. With a list of those that do, a table that is added later would be
    left out and nobody would notice."""
    text = CONTEXT + '\n[units]\na = { unit = "kcal/mol" }\n'
    assert _digest_of(tmp_path, CONTEXT) != _digest_of(tmp_path, text)


def test_evidence_source_is_not_treated_as_prose():
    """`source` is a text too, but `claimcheck.scrutiny` looks there for the word that marks a claim as a control, and
    its warning is written into `results/claims.json`."""
    assert "source" not in PROSE_KEYS
    assert "note" in PROSE_KEYS


# ── the inputs of the shared rule ────────────────────────────────────────────


def test_the_shared_rule_takes_every_declared_file_as_an_input(tmp_path):
    """Snakemake can only notice a change in a file that the rule names, so the list comes from `context.toml` itself.
    Results are left out: they are what the same rules write."""
    (tmp_path / "context.toml").write_text("""
[[datasets]]
id = "runs"
files = ["data/a.csv", "data/b.csv"]

[[datasets]]
id = "again"
files = ["data/b.csv", "results/summary.csv"]
""")
    assert declared_files(tmp_path) == ["data/a.csv", "data/b.csv"]
