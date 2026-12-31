"""`launchcheck` looks at a job a short time after its start and says whether it runs or has to be repaired.

Every kind of failure has to come back as "fix", and a healthy job has to be left alone. A job that still
runs has not passed yet. In the names of the tests, "returned" means returned to whoever started the job, to
be repaired. The exit code is 0 for ok, 1 for fix, 2 when nobody could be asked, and 3 while the job runs or
waits in the queue.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from functools import partial
from types import SimpleNamespace

import pytest

from claimcheck import launchcheck as lc

PY = sys.executable


#: A job that runs on. The tests stop it, and if one of them fails it ends by itself.
WORKS_ON = "import time\ntime.sleep(300)\n"


def run(tmp_path, code, *extra, expect=None, after="60"):
    """Start a small Python program through `launchcheck` and return the exit code and the report.

    `launchcheck` stops waiting when the job has ended, so a minute costs nothing where a job ends by itself.
    """
    script = tmp_path / "job.py"
    script.write_text(code)
    report = tmp_path / "report.json"
    argv = [
        "--expect",
        str(expect or tmp_path / "out.json"),
        "--after",
        after,
        "--log",
        str(tmp_path / "job.log"),
        "--report",
        str(report),
        *extra,
        "--",
        PY,
        str(script),
    ]
    rc = lc.main(argv)
    return rc, json.loads(report.read_text())


def writes(path, text="x"):
    """A line of Python that writes `text` to the file `path`."""
    return f"open({str(path)!r}, 'w').write({text!r})\n"


# ---- a command that is launched ------------------------------------------------------------------------------
def test_a_job_that_writes_its_output_is_ok(tmp_path):
    rc, rep = run(tmp_path, writes(tmp_path / "out.json"))
    assert rc == 0 and rep["verdict"] == "ok" and rep["outputs"][0]["status"] == "ok"


def test_exit_zero_having_written_nothing_is_returned(tmp_path):
    rc, rep = run(tmp_path, "pass\n")
    assert rc == 1 and rep["verdict"] == "fix"
    assert any("no file there" in r for r in rep["reasons"])


def test_a_failed_job_is_returned_with_the_end_of_its_log(tmp_path):
    rc, rep = run(tmp_path, "print('about to break')\nraise SystemExit(3)\n")
    assert rc == 1 and "the command exited 3" in rep["reasons"][0] and "about to break" in rep["log_tail"][-1]


def test_a_script_that_does_not_exist_is_returned_with_the_error_line(tmp_path):
    """Python itself starts, so only its log says that the script is missing."""
    report = tmp_path / "r.json"
    rc = lc.main(
        [
            "--expect",
            str(tmp_path / "out"),
            "--after",
            "60",
            "--log",
            str(tmp_path / "l"),
            "--report",
            str(report),
            "--",
            PY,
            str(tmp_path / "nowhere" / "run_edge.py"),
        ]
    )
    rep = json.loads(report.read_text())
    assert rc == 1 and any("can't open file" in e for e in rep["log_errors"])


def test_a_command_that_cannot_be_started_is_no_job(tmp_path):
    report = tmp_path / "r.json"
    rc = lc.main(
        [
            "--expect",
            str(tmp_path / "out"),
            "--log",
            str(tmp_path / "l"),
            "--report",
            str(report),
            "--",
            str(tmp_path / "no_such_program"),
        ]
    )
    assert rc == 1 and "no job" in json.loads(report.read_text())["reasons"][0]


def test_a_long_job_still_working_is_not_returned_and_is_not_a_pass(tmp_path):
    rc, rep = run(tmp_path, WORKS_ON, after="0.2")
    assert rc == 3 and rep["verdict"] == "running" and any("not yet" in r for r in rep["reasons"])
    os.kill(rep["job"]["pid"], 9)


def test_a_running_job_without_its_early_file_is_returned(tmp_path):
    """`--early` names a file that a healthy job writes at once."""
    rc, rep = run(tmp_path, WORKS_ON, "--early", str(tmp_path / "started.flag"), after="0.2")
    assert rc == 1 and any("should exist by now" in r for r in rep["reasons"])
    os.kill(rep["job"]["pid"], 9)


def judge_once_written(monkeypatch, path):
    """Let the time of `launchcheck` be up when the job has written to `path`, and not before. How long Python needs to
    start depends on what else the computer does."""

    def clock():
        return 60.0 if path.exists() and path.stat().st_size else 0.0

    monkeypatch.setattr(lc, "watch_command", partial(lc.watch_command, clock=clock, poll=0.05))


def test_a_running_job_with_its_early_file_is_left_alone(tmp_path, monkeypatch):
    judge_once_written(monkeypatch, tmp_path / "started.flag")
    code = writes(tmp_path / "started.flag") + WORKS_ON
    rc, rep = run(tmp_path, code, "--early", str(tmp_path / "started.flag"))
    assert rc == 3 and rep["verdict"] == "running"
    os.kill(rep["job"]["pid"], 9)


def test_a_running_job_whose_log_shows_a_traceback_is_returned(tmp_path, monkeypatch):
    judge_once_written(monkeypatch, tmp_path / "job.log")
    rc, rep = run(tmp_path, "print('Traceback (most recent call last):', flush=True)\n" + WORKS_ON)
    assert rc == 1 and any("error in the log" in r for r in rep["reasons"])
    os.kill(rep["job"]["pid"], 9)


def test_an_output_left_over_from_an_earlier_run_does_not_count(tmp_path):
    out = tmp_path / "out.json"
    out.write_text("old")
    os.utime(out, (time.time() - 3600, time.time() - 3600))
    rc, rep = run(tmp_path, "pass\n")
    assert rc == 1 and rep["outputs"][0]["status"] == "stale"
    rc, rep = run(tmp_path, "pass\n", "--allow-existing")
    assert rc == 0


def test_an_empty_output_is_returned(tmp_path):
    rc, rep = run(tmp_path, writes(tmp_path / "out.json", ""))
    assert rc == 1 and rep["outputs"][0]["status"] == "empty"


def test_two_of_three_array_outputs_are_not_enough(tmp_path):
    code = writes(tmp_path / "a.out") + writes(tmp_path / "b.out")
    rc, rep = run(tmp_path, code, "--min-files", "3", expect=tmp_path / "*.out")
    assert rc == 1 and rep["outputs"][0]["status"] == "short"
    rc, rep = run(tmp_path, code + writes(tmp_path / "c.out"), "--min-files", "3", expect=tmp_path / "*.out")
    assert rc == 0


def test_a_missing_output_directory_is_named(tmp_path):
    rc, rep = run(tmp_path, "pass\n", expect=tmp_path / "nodir" / "x.json")
    assert rc == 1 and "does not exist" in rep["outputs"][0]["note"]


def test_the_launched_process_outlives_the_check(tmp_path):
    go = tmp_path / "go"
    waits = f"import os, time\nwhile not os.path.exists({str(go)!r}):\n    time.sleep(0.05)\n"
    rc, _rep = run(tmp_path, waits + writes(tmp_path / "out.json"), after="0.2")
    go.touch()
    assert rc == 3
    for _ in range(600):
        if (tmp_path / "out.json").exists():
            break
        time.sleep(0.1)
    assert (tmp_path / "out.json").exists()


# ---- a process that is already running -----------------------------------------------------------------------
def test_a_process_that_is_not_there_and_left_nothing_is_returned(tmp_path):
    p = subprocess.Popen([PY, "-c", "pass"])
    p.wait()
    rc = lc.main(["--pid", str(p.pid), "--expect", str(tmp_path / "out"), "--after", "0"])
    assert rc == 1


def test_a_finished_process_with_its_output_is_ok(tmp_path):
    p = subprocess.Popen([PY, "-c", "pass"])
    p.wait()
    (tmp_path / "out").write_text("x")
    assert lc.main(["--pid", str(p.pid), "--expect", str(tmp_path / "out"), "--after", "0"]) == 0


def test_a_live_process_is_running(tmp_path, monkeypatch, capsys):
    p = subprocess.Popen([PY, "-c", "import time; time.sleep(300)"])
    ask = ["--pid", str(p.pid), "--expect", str(tmp_path / "out"), "--after", "0"]
    try:
        assert lc.main(ask) == 3
        # Some systems do not say when a process started.
        monkeypatch.setattr(lc, "_started", lambda pid: None)
        capsys.readouterr()
        assert lc.main(ask) == 3 and "the age of the outputs was not checked" in capsys.readouterr().out
    finally:
        p.kill()
        p.wait()


def test_on_windows_a_process_is_left_alone(monkeypatch, capsys):
    """`os.kill(pid, 0)` asks about a process here, and on Windows it interrupts it."""
    monkeypatch.setattr(lc.os, "kill", lambda pid, signal: pytest.fail("the process got a signal"))
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert lc.main(["--pid", "1", "--expect", "x", "--after", "0"]) == 2
    assert "--pid does not work on Windows" in capsys.readouterr().out


def test_a_file_that_a_process_wrote_at_once_is_not_too_old(tmp_path, monkeypatch):
    """Linux dates the folder of a process in /proc by the first look into it, which can be minutes after the start.
    So that date must not count."""
    stat = os.stat

    def late(path, **kwargs):
        return SimpleNamespace(st_ctime=time.time() + 60) if str(path).startswith("/proc/") else stat(path, **kwargs)

    p = subprocess.Popen([PY, "-c", "import time; time.sleep(300)"])
    try:
        (tmp_path / "out").write_text("x")
        monkeypatch.setattr(os, "stat", late)
        ask = ["--pid", str(p.pid), "--expect", "nothing", "--early", str(tmp_path / "out"), "--after", "0"]
        assert lc.main(ask) == 3
        os.utime(tmp_path / "out", (1e9, 1e9))
        assert lc.main(ask) == 1, "it is older than the process"
    finally:
        p.kill()
        p.wait()


# ---- the scheduler -------------------------------------------------------------------------------------------
def task(jobid="100_0", state="RUNNING", code="0:0", stderr="/w/logs/j_%A_%a.err"):
    """One line of `sacct`, the command that tells what Slurm knows about a job."""
    return dict(
        JobID=jobid,
        JobIDRaw="101",
        State=state,
        ExitCode=code,
        Submit="2026-11-26T10:00:00",
        StdOut="",
        StdErr=stderr,
        WorkDir="/w",
        JobName="edge",
        User="u",
        NodeList="k1",
    )


class FakeHost(lc.Host):
    """A cluster that answers from memory. Its clock stands at 1000 s, and the job was submitted then.

    `files` has the time, the size and the path of what is there, for each pattern.
    """

    def __init__(self, tasks, files=None, logs=None, broken=False):
        super().__init__("cluster")
        self.tasks, self.found, self.logs, self.broken = tasks, files or {}, logs or {}, broken

    def sacct(self, jobid):
        if self.broken:
            raise lc.Unanswerable("cluster: ssh timed out")
        return self.tasks

    def files(self, pattern):
        return self.found.get(pattern, [])

    def tail(self, path, n=200):
        return self.logs.get(path, [])

    def epoch(self, stamp):
        return 1000.0

    def now(self):
        return 1000.0


def watch(host, expect="/w/out", early=()):
    return lc.watch_slurm(host, "100", [expect], list(early), after=0)


def test_a_failed_task_returns_the_job_with_its_error():
    host = FakeHost(
        [task(state="FAILED", code="2:0")],
        logs={"/w/logs/j_100_0.err": ["python: can't open file '/x/run_edge.py': [Errno 2]"]},
    )
    rep = watch(host)
    assert rep["verdict"] == "fix" and "exit code 2:0 on k1" in rep["reasons"][0]
    assert rep["logs"] == ["/w/logs/j_100_0.err"] and "can't open file" in rep["log_errors"][0]


def test_one_failed_task_among_running_ones_is_returned_at_once():
    rep = watch(FakeHost([task("100_0", "RUNNING"), task("100_1", "FAILED", "1:0")]))
    assert rep["verdict"] == "fix"


def test_the_same_error_from_every_task_is_reported_once():
    line = "python: can't open file '/x/run_edge.py'"
    host = FakeHost(
        [task("100_0", "FAILED", "2:0"), task("100_1", "FAILED", "2:0")],
        logs={"/w/logs/j_100_0.err": [line], "/w/logs/j_100_1.err": [line]},
    )
    assert sum("can't open file" in r for r in watch(host)["reasons"]) == 1


def test_no_record_of_the_job_is_returned():
    rep = watch(FakeHost([]))
    assert rep["verdict"] == "fix" and rep["reasons"][0].startswith("no job")


def test_completed_with_output_is_ok_and_without_is_returned():
    done = [task(state="COMPLETED")]
    assert watch(FakeHost(done, files={"/w/out": [(2000.0, 10, "/w/out")]}))["verdict"] == "ok"
    assert watch(FakeHost(done))["verdict"] == "fix"


def test_an_output_older_than_the_submission_is_returned():
    rep = watch(FakeHost([task(state="COMPLETED")], files={"/w/out": [(10.0, 10, "/w/out")]}))
    assert rep["verdict"] == "fix" and rep["outputs"][0]["status"] == "stale"


@pytest.mark.parametrize(
    "state,verdict",
    [
        ("RUNNING", "running"),
        ("PENDING", "queued"),
        ("CANCELLED by 5", "fix"),
        ("TIMEOUT", "fix"),
        ("OUT_OF_MEMORY", "fix"),
    ],
)
def test_each_scheduler_state_has_one_verdict(state, verdict):
    assert watch(FakeHost([task(state=state)]))["verdict"] == verdict


def test_a_queued_job_is_not_asked_for_its_early_files():
    assert watch(FakeHost([task(state="PENDING")]), early=["/w/started"])["verdict"] == "queued"
    assert watch(FakeHost([task(state="RUNNING")]), early=["/w/started"])["verdict"] == "fix"


def test_a_host_that_cannot_be_asked_is_untestable_and_not_a_pass(monkeypatch, capsys):
    monkeypatch.setattr(lc, "Host", lambda name=None: FakeHost([], broken=True))
    assert lc.main(["--slurm", "100", "--expect", "/w/out", "--after", "0"]) == 2
    assert "UNTESTABLE" in capsys.readouterr().out


def test_the_log_name_pattern_is_filled_for_each_task():
    """In the name of a log %x stands for the job name, %A and %a for the array and its task, %j for the
    number of the task's own job and %N for the node."""
    row = task("200_7", stderr="logs/%x_%A_%a_%j_%N.err")
    assert lc.log_path(row["StdErr"], row) == "/w/logs/edge_200_7_101_k1.err"
    # A width fills up a number with zeros, and does nothing to a name.
    assert lc.log_path("%5x_%A_%4a.err", row) == "/w/edge_200_0007.err"


def test_a_submission_is_followed_to_the_scheduler(tmp_path):
    """The command that submits a job ends at once. The job that it submitted is what counts."""
    host = FakeHost([task(state="FAILED", code="2:0")])
    rep = lc.watch_command(
        host, [PY, "-c", "print('Submitted batch job 100')"], ["/w/out"], [], log=tmp_path / "s.log", after=60
    )
    assert rep["job"]["kind"] == "slurm" and rep["job"]["id"] == "100" and rep["verdict"] == "fix"


def test_a_submission_that_fails_is_no_scheduler_job(tmp_path):
    rep = lc.watch_command(
        FakeHost([]),
        [PY, "-c", "raise SystemExit('sbatch: error: invalid partition')"],
        ["/w/out"],
        [],
        log=tmp_path / "s.log",
        after=60,
    )
    assert rep["verdict"] == "fix" and rep["job"]["kind"] == "command"


# ---- the commands sent to a host -----------------------------------------------------------------------------
def as_if_remote(command, timeout=60.0):
    """Stand in for ssh, and run here what the other computer would receive."""
    assert command[0] == "ssh"
    return lc.run_command(["bash", "-c", command[-1]], timeout)


linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the other machine has to be Linux")


def test_another_machine_that_is_no_linux_cannot_be_asked(tmp_path, monkeypatch):
    """A Mac has another `stat`, and an empty list would read as a missing output."""
    stat = tmp_path / "stat"
    stat.write_text("#!/bin/sh\nexit 1\n")
    stat.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    with pytest.raises(lc.Unanswerable, match="anywhere: not a Linux machine"):
        lc.Host("anywhere", runner=as_if_remote).files(f"{tmp_path}/*")


@linux_only
def test_the_remote_listing_finds_files_with_spaces_and_sizes(tmp_path):
    d = tmp_path / "Crystal structure"
    d.mkdir()
    (d / "a.json").write_text("abc")
    (d / "b.json").write_text("")
    (d / "empty_dir").mkdir()
    host = lc.Host("anywhere", runner=as_if_remote)
    found = {os.path.basename(p): s for _m, s, p in host.files(f"{d}/*")}
    assert found == {"a.json": 3, "b.json": 0, "empty_dir": 0}
    assert host.files(f"{d}/*.nothing") == []
    assert host.tail(str(d / "a.json")) == ["abc"] and host.tail(str(d / "absent")) == []
    assert abs(host.now() - time.time()) < 60


@linux_only
def test_two_stars_reach_all_folders_below_on_both_machines(tmp_path):
    (tmp_path / "a" / "b").mkdir(parents=True)
    for folder in (tmp_path, tmp_path / "a", tmp_path / "a" / "b"):
        (folder / "f.txt").write_text("x")
    here, there = lc.Host(), lc.Host("anywhere", runner=as_if_remote)
    found = [sorted(p for _m, _s, p in host.files(f"{tmp_path}/**/f.txt")) for host in (here, there)]
    assert len(found[0]) == 3 and found[0] == found[1]


@linux_only
def test_remote_listing_skips_broken_symlinks(tmp_path):
    (tmp_path / "good.json").write_text("ok")
    os.symlink(tmp_path / "does_not_exist", tmp_path / "broken.json")
    host = lc.Host("anywhere", runner=as_if_remote)
    found = {os.path.basename(p): s for _m, s, p in host.files(f"{tmp_path}/*.json")}
    assert found == {"good.json": 2}


def test_ssh_sbatch_parsable_is_followed_to_the_scheduler(tmp_path):
    """With `--parsable`, `sbatch` prints the number of the job and no sentence around it."""
    fake_ssh = tmp_path / "ssh"
    fake_ssh.write_text("#!/usr/bin/env bash\necho 54321\n")
    fake_ssh.chmod(0o755)
    host = FakeHost([task("54321", state="COMPLETED")], files={"/w/out": [(100.0, 10, "/w/out")]})
    rep = lc.watch_command(
        host,
        [str(fake_ssh), "cluster", "sbatch", "--parsable", "run.sbatch"],
        ["/w/out"],
        [],
        log=tmp_path / "s.log",
        after=60,
        since=50.0,
        sleep=lambda _: None,
    )
    assert rep["verdict"] == "ok" and rep["job"]["kind"] == "slurm" and rep["job"]["id"] == "54321"


def test_a_remote_command_that_fails_is_unanswerable():
    host = lc.Host("anywhere", runner=lambda command, timeout: (255, "ssh: connect to host failed"))
    with pytest.raises(lc.Unanswerable, match="connect to host failed"):
        host.files("/x")


# ---- usage ---------------------------------------------------------------------------------------------------
def test_a_check_with_nothing_expected_is_refused():
    with pytest.raises(SystemExit):
        lc.main(["--pid", "1"])


def test_exactly_one_kind_of_job_is_required(tmp_path):
    with pytest.raises(SystemExit):
        lc.main(["--expect", "x"])
    with pytest.raises(SystemExit):
        lc.main(["--expect", "x", "--pid", "1", "--slurm", "2"])
