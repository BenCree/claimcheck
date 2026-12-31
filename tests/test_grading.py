"""Tests of `grading`, which says how much is known about where a file comes from.

It reads the records that Snakemake keeps and gives each file a grade, from NONE (no rule made it) to VERIFIED (a
second run on the same inputs gave the same bytes). A file may be quoted when a completed run has made it and nothing
has changed since.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest
from _snakemake import snakemake_cmd, why_not

from claimcheck import grading

#: Two rules that make a file. `stable` always writes the same, and `wobbly` adds the time in nanoseconds, so its
#: file is never the same twice.
SNAKEFILE = """
rule all:
    input: "results/stable.txt", "results/wobbly.txt"

rule stable:
    input: "in.txt"
    output: "results/stable.txt"
    shell: "cat {input} > {output}"

rule wobbly:
    input: "in.txt"
    output: "results/wobbly.txt"
    shell: "cat {input} > {output}; date +%s%N >> {output}"
"""

#: Three kinds of files that Snakemake records differently: a large input, a temporary file, and a folder.
OTHER_KINDS = """
rule all:
    input: "results/of_large.txt", "results/of_temp.txt", "results/folder"

rule of_large:
    input: "large.csv"
    output: "results/of_large.txt"
    shell: "wc -l < {input} > {output}"

rule passing:
    input: "in.txt"
    output: temp("work/passing.txt")
    shell: "cat {input} > {output}"

rule of_temp:
    input: "work/passing.txt"
    output: "results/of_temp.txt"
    shell: "cat {input} > {output}"

rule folder:
    input: "in.txt"
    output: directory("results/folder")
    shell: "mkdir -p {output}/deep; cp {input} {output}/deep/a.txt"
"""


MINIMAL_CONTEXT = '[project]\nname = "graded"\n'


def _run_snakemake(work: Path, *targets: str) -> subprocess.CompletedProcess:
    sm = snakemake_cmd()
    assert sm is not None
    return subprocess.run([*sm, "-c1", *(targets or ("all",))], cwd=str(work), capture_output=True, text=True)


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """A project that Snakemake has run. A test that changes something uses the copy from `fresh`."""
    if snakemake_cmd() is None:
        pytest.skip(why_not())
    work = tmp_path_factory.mktemp("graded") / "proj"
    work.mkdir(parents=True)
    (work / "Snakefile").write_text(SNAKEFILE)
    (work / "in.txt").write_text("hello\n")
    # The command line refuses a folder without a context.toml.
    (work / "context.toml").write_text(MINIMAL_CONTEXT)
    r = _run_snakemake(work)
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
    return work


@pytest.fixture
def fresh(project, tmp_path):
    """A copy of the project that a test may change."""
    work = tmp_path / "proj"
    shutil.copytree(project, work, symlinks=True)
    return work


# ---------------------------------------------------------------------------
# Reading the records of Snakemake
# ---------------------------------------------------------------------------


def test_the_record_is_found_where_snakemake_put_it_and_nowhere_else(fresh):
    """There is a record for a file that Snakemake made, and none for one that somebody put there."""
    rec = grading.run_record(fresh, "results/stable.txt")
    assert rec is not None, "no record for a file Snakemake definitely produced"
    assert rec["rule"] == "stable"
    assert any(k.endswith("in.txt") for k in rec["input_checksums"]), rec

    (fresh / "results" / "stray.txt").write_text("nobody made me\n")
    assert grading.run_record(fresh, "results/stray.txt") is None


def test_the_key_encoding_matches_a_filename_snakemake_itself_wrote(project):
    """`_record_path` works out under which name Snakemake keeps a record, which is not a public part of Snakemake. So
    the answer is compared with a name that Snakemake has chosen itself."""
    store = project / ".snakemake" / "metadata"
    written = {p.resolve() for p in store.rglob("*") if p.is_file()}
    ours = grading._record_path(store, "results/stable.txt").resolve()
    assert ours in written, f"{ours} is not among {sorted(written)}"


def test_a_long_output_path_is_split_the_way_snakemake_splits_it():
    """The name of a record is made from the path of the output. When it is too long for the file system it is cut into
    pieces, and all but the last are folders whose names begin with `@`."""
    p = grading._record_path(Path("/store"), "x" * 400)
    parts = p.relative_to("/store").parts
    assert len(parts) > 1, "a 400-character key was not split at all"
    assert all(s.startswith("@") for s in parts[:-1])
    assert not parts[-1].startswith("@")


def test_grading_writes_nothing_at_all(fresh):
    """Snakemake keeps the record of the runs, and grading must not add anything to it. So every file is compared
    before and after."""

    def snapshot():
        return {str(p.relative_to(fresh)): grading.digest(p) for p in sorted(fresh.rglob("*")) if p.is_file()}

    before = snapshot()
    grading.report(fresh)
    grading.quotable(fresh)
    assert snapshot() == before


# ---------------------------------------------------------------------------
# The grades
# ---------------------------------------------------------------------------


def test_executed_and_none_are_told_apart(fresh):
    """One file comes from a completed run, the other was put there by somebody."""
    good = grading.grade(fresh, "results/stable.txt")
    assert (good.grade, good.quotable, good.rule) == ("EXECUTED", True, "stable")

    (fresh / "results" / "unclaimed.csv").write_text("a,b\n1,2\n")
    bad = grading.grade(fresh, "results/unclaimed.csv")
    assert (bad.grade, bad.quotable) == ("NONE", False)
    assert "no record of a run" in bad.why and "--force results/unclaimed.csv" in bad.why


def test_a_changed_input_makes_the_output_unquotable(fresh):
    """When the input has changed, the output is still the result of a run, but not of the data that is there now. The
    answer names the input."""
    before = grading.grade(fresh, "results/stable.txt")
    assert before.quotable and not before.stale

    (fresh / "in.txt").write_text("something else entirely\n")

    after = grading.grade(fresh, "results/stable.txt")
    assert after.grade == "EXECUTED", "a moved input is not 'the rule never ran'"
    assert after.stale and not after.quotable
    assert [Path(c).name for c in after.changed_inputs] == ["in.txt"]
    assert "not computed from the data now present" in after.why


def test_a_large_input_a_temporary_input_and_a_folder_are_graded_as_well(tmp_path):
    """Snakemake keeps no checksum of an input over 1 MB, so its time decides. A temporary input is gone after the run,
    and that is no change. A file in a folder that a rule made has no record of its own."""
    if snakemake_cmd() is None:
        pytest.skip(why_not())
    (tmp_path / "Snakefile").write_text(OTHER_KINDS)
    (tmp_path / "in.txt").write_text("hello\n")
    large = tmp_path / "large.csv"
    large.write_text("x,y\n" + "1,2\n" * 300_000)
    r = _run_snakemake(tmp_path)
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
    assert grading.run_record(tmp_path, "results/of_large.txt")["input_checksums"] == {}
    assert not (tmp_path / "work/passing.txt").exists()

    # All three may be quoted after the run.
    before = grading.grade_all(tmp_path)
    assert sorted(before) == ["results/folder/deep/a.txt", "results/of_large.txt", "results/of_temp.txt"]
    assert all(g.quotable for g in before.values()), [g.render() for g in before.values()]

    # Both inputs change, and their time is set ten minutes ahead.
    for changed in (large, tmp_path / "in.txt"):
        changed.write_text(changed.read_text().replace("2", "9", 1).replace("hello", "other"))
        os.utime(changed, (changed.stat().st_atime, changed.stat().st_mtime + 600))
    after = grading.grade_all(tmp_path)
    assert {k: g.changed_inputs for k, g in after.items()} == {
        "results/folder/deep/a.txt": ("in.txt",),
        "results/of_large.txt": ("large.csv",),
        "results/of_temp.txt": ("in.txt",),
    }
    assert not any(g.quotable for g in after.values())


def test_results_behind_a_link_to_another_disk_keep_their_grade(fresh, tmp_path):
    """The rule calls the file `results/stable.txt`, wherever the folder is. A new run in a copy would write through
    the link and into the real results, so these files are not made again."""
    disk = tmp_path / "other_disk"
    shutil.move(fresh / "results", disk)
    (fresh / "results").symlink_to(disk)
    before = {p.name: p.read_text() for p in disk.iterdir()}
    assert {k: g.quotable for k, g in grading.grade_all(fresh).items()} == {
        "results/stable.txt": True,
        "results/wobbly.txt": True,
    }
    assert grading.reproduce(fresh) == {}
    assert {p.name: p.read_text() for p in disk.iterdir()} == before


def _file_record(root: Path, output: str, content: str | bytes) -> None:
    """Put a record for `output` where Snakemake would."""
    store = root / ".snakemake" / "metadata"
    store.mkdir(parents=True, exist_ok=True)
    grading._record_path(store, output).write_bytes(content if isinstance(content, bytes) else content.encode())


@pytest.mark.parametrize("damaged", [b"\xff\xfe", b"[1]", b'{"rule": '])
def test_a_damaged_record_counts_as_none(tmp_path, damaged):
    (tmp_path / "a.csv").write_text("x\n")
    _file_record(tmp_path, "a.csv", damaged)
    assert grading.grade(tmp_path, "a.csv").grade == "NONE"
    assert grading.crashed(tmp_path) == []


def test_a_file_that_is_not_there_is_not_called_on_disk(tmp_path):
    assert grading.grade(tmp_path, "typo.csv").why.startswith("not on disk")


def test_the_page_that_the_rule_belief_wrote_may_be_quoted(tmp_path):
    """The rule `belief` renews the page of the rule `check_claims`, so the page is newer than the older record."""
    (tmp_path / "results").mkdir()
    for name, rule, end in (("claims.json", "check_claims", 1000.0), ("belief.json", "belief", 2000.0)):
        (tmp_path / "results" / name).write_text("{}")
        record = {"rule": rule, "shellcmd": "claimcheck.dashboard", "endtime": end}
        _file_record(tmp_path, f"results/{name}", json.dumps(record))
        os.utime(grading._record_path(tmp_path / ".snakemake" / "metadata", f"results/{name}"), (end, end))
    page = tmp_path / "results" / "dashboard.html"
    page.write_text("")
    os.utime(page, (2000.0, 2000.0))
    assert grading.grade(tmp_path, page).quotable
    # If somebody changes it, only the rule can be asked for, because no rule declares the page.
    os.utime(page, (9000.0, 9000.0))
    assert "`snakemake -c1 --force belief`" in grading.grade(tmp_path, page).why


def test_the_hint_asks_for_an_output_as_its_rule_declares_it(tmp_path):
    """That can be a folder around the file, or a path from `/`, also outside the project. A space needs quotes."""
    root = tmp_path / "project"
    for output, file in (
        ("results/runs/A", "results/runs/A/traj.csv"),
        (str(root / "results/full.txt"), "results/full.txt"),
        (str(tmp_path / "elsewhere.csv"), "../elsewhere.csv"),
        ("results/my table.csv", "results/my table.csv"),
    ):
        (root / file).parent.mkdir(parents=True, exist_ok=True)
        (root / file).write_text("")
        _file_record(root, output, json.dumps({"rule": "one_for_each_{name}", "endtime": 1000.0}))
        assert f"`snakemake -c1 --force {shlex.quote(output)}`" in grading.grade(root, file).why


def test_an_output_touched_after_its_run_is_refused(fresh):
    """Snakemake keeps no digest of an output. So the only sign that somebody changed it is that it is newer than the
    end of its run."""
    target = fresh / "results/stable.txt"
    assert grading.grade(fresh, target).quotable

    os.utime(target, (target.stat().st_atime, target.stat().st_mtime + 600))

    after = grading.grade(fresh, target)
    assert after.grade == "EXECUTED" and after.stale and not after.quotable
    assert "newer than the endtime" in after.why and "`snakemake -c1 --force results/stable.txt`" in after.why


def test_a_job_that_started_and_never_finished_is_declared(fresh):
    """Snakemake leaves a mark when a run is killed in the middle. It is written by hand here, under the name from
    `_record_path` that a test above compares with Snakemake."""
    assert grading.grade(fresh, "results/stable.txt").grade == "EXECUTED"

    marker = grading._record_path(fresh / ".snakemake" / "incomplete", "results/stable.txt")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"external_jobid": None}))

    g = grading.grade(fresh, "results/stable.txt")
    assert (g.grade, g.quotable) == ("DECLARED", False)
    assert "did not finish" in g.why


def test_a_record_that_outlived_its_file_is_declared_not_executed(fresh):
    """The record is still there and the file is not, so EXECUTED would describe a file that nobody can open."""
    assert grading.grade(fresh, "results/stable.txt").grade == "EXECUTED"
    (fresh / "results/stable.txt").unlink()
    g = grading.grade(fresh, "results/stable.txt")
    assert (g.grade, g.quotable) == ("DECLARED", False)
    assert "it is gone" in g.why


def test_the_quotable_line_sits_where_the_ladder_says(fresh):
    """From EXECUTED on a file may be quoted, as long as nothing has changed since."""
    mk = grading.Grade
    assert not mk("p", "NONE").quotable
    assert not mk("p", "DECLARED").quotable
    assert mk("p", "EXECUTED").quotable
    assert mk("p", "REPRODUCED").quotable
    assert mk("p", "VERIFIED").quotable
    assert not mk("p", "VERIFIED", stale=True).quotable


# ---------------------------------------------------------------------------
# The two highest grades, which need a second run
# ---------------------------------------------------------------------------


def test_reproduction_separates_a_deterministic_rule_from_one_that_is_not(fresh):
    """For Snakemake both files are up to date. Only a second run shows that one depends on its inputs alone and the
    other on the clock."""
    done = grading.reproduce(fresh)
    assert done["results/stable.txt"] is True
    assert done["results/wobbly.txt"] is False, (
        "a rule that appends the nanosecond clock came back identical, which means the re-run did not happen"
    )

    graded = grading.grade_all(fresh, reproduced=[k for k, v in done.items() if v])
    assert graded["results/stable.txt"].grade == "VERIFIED"
    assert graded["results/wobbly.txt"].grade == "EXECUTED"


def test_reproduction_does_not_touch_the_tree_it_is_checking(fresh):
    """The second run works in a copy of the project. The times are compared too, because a file that is written again
    in place would have the same content and a new time."""

    def snapshot():
        return {
            str(p.relative_to(fresh)): (grading.digest(p), p.stat().st_mtime)
            for p in sorted(fresh.rglob("*"))
            if p.is_file()
        }

    before = snapshot()
    grading.reproduce(fresh)
    assert snapshot() == before


def test_a_reproduction_clears_an_mtime_doubt_but_never_a_moved_input(fresh):
    """When a second run gives the same bytes, it does not matter who touched the file in between. When an input has
    changed, the file still does not come from the data that is there now."""
    target = fresh / "results/stable.txt"
    os.utime(target, (target.stat().st_atime, target.stat().st_mtime + 600))
    assert not grading.grade(fresh, target).quotable

    g = grading.grade(fresh, target, reproduced=True)
    assert (g.grade, g.quotable) == ("VERIFIED", True)
    assert "newer" not in g.why

    (fresh / "in.txt").write_text("moved\n")
    g = grading.grade(fresh, target, reproduced=True)
    assert (g.grade, g.quotable) == ("REPRODUCED", False)


def test_a_file_no_rule_produces_cannot_take_the_re_run_down_with_it(fresh):
    """Snakemake stops when it is asked for a file that no rule makes. One such file must not keep the others from
    being checked."""
    (fresh / "results/handmade.csv").write_text("a\n1\n")
    done = grading.reproduce(fresh)
    assert "results/handmade.csv" not in done
    assert done["results/stable.txt"] is True


# ---------------------------------------------------------------------------
# The command line and its exit status
# ---------------------------------------------------------------------------


def test_check_exits_nonzero_only_when_something_is_refused(fresh, capsys):
    ok = grading.main([str(fresh), "results/stable.txt", "--check"])
    capsys.readouterr()
    assert ok == 0

    (fresh / "in.txt").write_text("changed\n")
    bad = grading.main([str(fresh), "results/stable.txt", "--check"])
    out = capsys.readouterr().out
    assert bad == 1
    assert "REFUSED" in out


def test_a_file_that_does_not_come_back_the_same_fails_the_command(fresh, tmp_path, capsys):
    """A script sees only the exit status, so a file that comes out different has to show there."""
    out = tmp_path / "grades.json"
    assert grading.main([str(fresh), "--reproduce", "--json", str(out)]) == 1
    assert "NOT REPRODUCED  results/wobbly.txt" in capsys.readouterr().out
    graded = json.loads(out.read_text())["grades"]
    assert {k: (g["grade"], g["quotable"]) for k, g in graded.items()} == {
        "results/stable.txt": ("VERIFIED", True),
        "results/wobbly.txt": ("EXECUTED", False),
    }
    assert "did not write these bytes again" in graded["results/wobbly.txt"]["why"]
    assert grading.main([str(fresh), "results/stable.txt", "--reproduce"]) == 0


def test_the_report_is_json_and_carries_the_evidence(fresh, tmp_path):
    """The report holds the command and the time of the run, so a reader can run the command again."""
    out = tmp_path / "grades.json"
    assert grading.main([str(fresh), "--json", str(out)]) == 0
    d = json.loads(out.read_text())
    assert d["files"] == d["quotable"] == 2
    one = d["grades"]["results/stable.txt"]
    assert one["grade"] == "EXECUTED" and one["rule"] == "stable"
    assert "cat" in one["shellcmd"] and one["endtime"]


def test_grading_a_project_that_never_ran_says_so_rather_than_crashing(tmp_path):
    """A fresh clone has no `.snakemake` folder."""
    (tmp_path / "results").mkdir()
    (tmp_path / "results/x.csv").write_text("a\n1\n")
    graded = grading.grade_all(tmp_path)
    assert [g.grade for g in graded.values()] == ["NONE"]
    assert grading.quotable(tmp_path) == {}


# ---------------------------------------------------------------------------
# Reading the log of a rule
# ---------------------------------------------------------------------------


def _with_log(tmp_path, text, rule="r"):
    """A project whose Snakemake store records one rule with one log."""
    import base64
    import json

    root = tmp_path / "proj"
    (root / ".snakemake" / "metadata").mkdir(parents=True)
    (root / "context.toml").write_text(MINIMAL_CONTEXT)
    (root / "logs").mkdir()
    (root / "logs" / "r.log").write_text(text)
    key = base64.urlsafe_b64encode(b"results/out.csv").decode()
    (root / ".snakemake" / "metadata" / key).write_text(json.dumps({"rule": rule, "log": ["logs/r.log"]}))
    return root


def test_a_crash_in_the_log_is_found_even_though_the_job_exited_cleanly(tmp_path):
    """A program can catch its own crash and still end without an error. For Snakemake the job is then done, and only
    the log shows the crash."""
    from claimcheck.grading import crashed

    root = _with_log(tmp_path, "scoring frame 1\nxtb died with signal 11\ndone\n")
    out = crashed(root)
    assert len(out) == 1 and out[0]["fatal"] == 1
    assert "died with signal 11" in out[0]["messages"][0]["text"]


def test_a_clean_log_is_silent(tmp_path):
    """A check that also reports healthy logs is soon read by nobody."""
    from claimcheck.grading import crashed

    assert crashed(_with_log(tmp_path, "wrote 32 rows\n0 errors\nfinished\n")) == []


def test_the_phrases_that_made_the_first_version_useless_are_exempt(tmp_path):
    """These lines come from healthy runs and only look like trouble, such as a count of zero failures, the word
    FAILURE in a note, a falsified claim, or `nan` inside a name."""
    from claimcheck.grading import crashed

    clean = (
        "x7175a: {'rows': 20, 'failed': 0}\n"
        "note (not evidence): THE FAILURE IS THE ENSEMBLE, NOT THE SELECTOR\n"
        "[falsified] water_model --dominates_error_of--> potential_choice\n"
        "rnd.append(np.nanmedian(x))\n"
        "ewald_error_tolerance 0.0005\n"
        "Exiting LEaP: Errors = 0; Warnings = 7\n"
    )
    assert crashed(_with_log(tmp_path, clean)) == []


def test_a_harmless_word_does_not_hide_a_crash_on_the_same_line(tmp_path):
    out = grading.crashed(_with_log(tmp_path, "stderr: Killed\nError: 0xC0000005 Segmentation fault\n"))
    assert out[0]["fatal"] == 2


def test_one_warning_repeated_is_one_message_with_a_count(tmp_path):
    """One warning that comes 40 times is one problem, and nobody reads a report of 40 lines to its end."""
    from claimcheck.grading import crashed

    root = _with_log(tmp_path, "RuntimeWarning: All-NaN slice encountered\n" * 40)
    out = crashed(root)
    assert out[0]["distinct"] == 1
    assert out[0]["messages"][0]["count"] == 40
    assert out[0]["fatal"] == 0, "a warning is not a crash"


def test_a_suspect_line_is_reported_and_does_not_fail_the_check(tmp_path):
    """Only a certain crash makes the command fail."""
    from claimcheck.grading import crashed, main

    root = _with_log(tmp_path, "WARNING: failed to reach tolerance, retrying\n")
    out = crashed(root)
    assert out and out[0]["fatal"] == 0 and out[0]["suspect"] == 1
    assert main([str(root), "--crashed"]) == 0
    hard = _with_log(tmp_path / "b", "Traceback (most recent call last):\n")
    assert main([str(hard), "--crashed"]) == 1


# ---------------------------------------------------------------------------
# Outputs with a wildcard, such as `data/{tag}.csv`
# ---------------------------------------------------------------------------
#
# `--origins` asks whether a rule makes a file, so it has to know which files such a name stands for.


def test_produces_matches_a_wildcard_output():
    from claimcheck.grading import _produces

    outputs = {"data/scores_{tag}_per_molecule.csv"}
    assert _produces("data/scores_model_a_v2_per_molecule.csv", outputs)
    assert _produces("data/scores_model_b_per_molecule.csv", outputs)


def test_produces_still_matches_a_literal_output():
    from claimcheck.grading import _produces

    assert _produces("data/profiles.csv", {"data/profiles.csv"})


def test_produces_refuses_a_file_the_pattern_does_not_reach():
    from claimcheck.grading import _produces

    outputs = {"data/scores_{tag}_per_molecule.csv"}
    assert not _produces("data/scores_model_a_profiles.csv", outputs)
    assert not _produces("data/per_molecule.csv", outputs)


def test_a_wildcard_never_swallows_a_path_separator():
    """In this check a wildcard stands for one part of a path, although Snakemake lets it stand for more. If it could
    be `nested/thing` here, one rule would claim every file below its folder."""
    from claimcheck.grading import _produces

    assert not _produces("data/nested/thing.csv", {"data/{x}.csv"})


def test_two_wildcards_in_one_path_both_bind():
    from claimcheck.grading import _produces

    outputs = {"data/{slug}/cost_{device}.csv"}
    assert _produces("data/run7/cost_cpu.csv", outputs)
    assert not _produces("data/run7/cost.csv", outputs)


def test_a_constrained_wildcard_is_read_as_a_wildcard():
    """In Snakemake a wildcard may say which values it allows, as in `{device,(cpu|cuda)}`."""
    from claimcheck.grading import _produces

    assert _produces("data/cost_cpu.csv", {"data/cost_{device,(cpu|cuda)}.csv"})


def test_only_a_shared_rule_may_have_more_in_front():
    from claimcheck.grading import _produces

    shared = {"{ROOT}/data/x_{n}.csv", "{ROOT}/data/y_{{n,[^/]+}}.csv"}
    for declared in ("data/x_1.csv", "data/y_1.csv"):
        assert _produces(declared, shared, tail_match=True) and not _produces(declared, shared)
    assert not _produces("other/data/x_1.csv", {"data/x_{n}.csv"}, tail_match=True)


def test_a_rule_on_one_line_in_a_worktree_is_found(tmp_path):
    """In a worktree of git, `.git` is a file. The shared rules are in the folder `workflow` beside it."""
    (tmp_path / ".git").write_text("gitdir: elsewhere\n")
    (tmp_path / "workflow").mkdir()
    (tmp_path / "workflow" / "shared.smk").write_text(
        'rule a:\n    output: "data/a.csv"\n    shell: "x > data/c.csv"\n'
    )
    project = tmp_path / "project"
    project.mkdir()
    (project / "Snakefile").write_text('rule b:\n    output: csv="data/b.csv"\n')
    (project / "context.toml").write_text(
        '[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["data/a.csv", "data/b.csv", "data/c.csv"]\n'
    )
    assert [row["ok"] for row in grading.check_origins(project)] == [True, True, False]


# ---------------------------------------------------------------------------
# Whether the project has a graph, results/graph.ttl
# ---------------------------------------------------------------------------
#
# With this file the command prints "in the system", because `claimcheck.corpus` can join the verdicts with those of
# other projects.


def _graded_dir(tmp_path: Path) -> Path:
    root = tmp_path / "proj"
    (root / "results").mkdir(parents=True)
    (root / "context.toml").write_text(MINIMAL_CONTEXT)
    (root / "results" / "x.csv").write_text("a\n1\n")
    return root


def test_a_directory_with_no_graph_says_so_loudly_and_in_the_report(tmp_path, capsys):
    root = _graded_dir(tmp_path)
    assert grading.in_the_system(root)["exists"] is False
    rep = grading.report(root)
    assert rep["graph_ttl"]["exists"] is False and rep["in_the_system"] is False
    assert grading.main([str(root)]) == 0  # no graph is a note, and no failure
    out = capsys.readouterr().out
    assert "NOT IN THE SYSTEM" in out and "results/graph.ttl" in out


def test_the_same_directory_with_a_graph_says_it_is_in_the_system(tmp_path, capsys):
    root = _graded_dir(tmp_path)
    (root / "results" / "graph.ttl").write_text("# a graph\n")
    assert grading.in_the_system(root)["exists"] is True
    rep = grading.report(root)
    assert rep["graph_ttl"]["exists"] is True
    # The file may not be quoted, and that does not change the answer: the report and the printed line say the same.
    assert rep["quotable"] == 0 and rep["in_the_system"] is True
    assert grading.main([str(root)]) == 0
    out = capsys.readouterr().out
    assert "in the system:" in out and "NOT IN THE SYSTEM" not in out


def test_quotable_and_in_the_system_are_two_questions(fresh):
    """Snakemake has made both files, so both may be quoted. The project has no graph yet, and that is a second
    question."""
    rep = grading.report(fresh)
    assert rep["quotable"] == rep["files"] == 2
    assert rep["in_the_system"] is False and rep["graph_ttl"]["exists"] is False
    (fresh / "results" / "graph.ttl").write_text("# a graph\n")
    assert grading.report(fresh, ["results/stable.txt"])["in_the_system"] is True
