"""Look at a job one minute after its start: is it running, and does it write what it should?

A job can die in its first second, for example because a path does not exist on that machine, and nobody notices until
hours later. This command waits a minute and then looks for the job, for the files it should write, and for errors in
its log.

    # start a command here, wait, then judge it
    python -m claimcheck.launchcheck --expect 'results/claims.json' -- snakemake -c4 all

    # a Slurm job, with the outputs on another machine
    python -m claimcheck.launchcheck --host cluster --slurm 12345 --expect '/work/x/r3/*/receipt.json' --min-files 3

    # submit and watch in one step: the job id is read from "Submitted batch job N"
    python -m claimcheck.launchcheck --host cluster --expect '/work/x/out.json' -- ssh cluster sbatch run.sbatch

    # a process that is already running
    python -m claimcheck.launchcheck --pid 12345 --expect out.json --log run.log

There are five answers, each with an exit status:

    ok          0  the job is over, and every --expect pattern has a file with content, not older than the launch
    fix         1  the job failed, or there is none. Or it is over, and an expected file is missing, empty or older
                   than the launch, or there are fewer than --min-files. Or it runs, and an --early file is missing or
                   the log shows an error
    untestable  2  the scheduler or the machine could not be asked
    running     3  the job runs, and nothing looks wrong so far
    queued      3  the scheduler has not started the job

Only `ok` is a pass. After `running` and `queued`, look again later. Nobody can say how a process given with --pid has
ended, so there an error in the log means `fix` too.

A long job has no result after a minute, and that alone is no fault. Name with --early what a healthy run writes at
once, such as its log or its output folder. If the job is short, give its result to --early as well.

`docs/launchcheck.md` has more on each answer, and says what this check cannot see.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shlex
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from claimcheck.exceptions import Unanswerable

#: How many seconds to wait before judging.
AFTER_S = 60.0

#: A file may seem this many seconds older than the launch, because another machine gives its times in whole seconds.
FRESH_SLACK_S = 2.0

#: How many lines to read from the end of a log, and how many of those to show.
TAIL_LINES = 200
SHOWN_LINES = 15

#: The exit status that goes with each answer.
EXIT = {"ok": 0, "fix": 1, "untestable": 2, "running": 3, "queued": 3}

#: The states of Slurm in which a job runs, in which it waits, and in which it ended badly.
LIVE_RUNNING = {"RUNNING", "COMPLETING", "SUSPENDED", "RESIZING", "STAGE_OUT"}
LIVE_QUEUED = {"PENDING", "REQUEUED", "CONFIGURING"}
BAD = {"FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "PREEMPTED"}

#: What to ask Slurm about each task of a job.
SACCT_FIELDS = [
    "JobID",
    "JobIDRaw",
    "State",
    "ExitCode",
    "Submit",
    "StdOut",
    "StdErr",
    "WorkDir",
    "JobName",
    "User",
    "NodeList",
]

#: Lines that mean that something broke. The list is narrow on purpose, because one hit sends the job back.
ERROR_PATTERNS = (
    r"Traceback \(most recent call last\)",
    r"Error in (rule|line) ",
    r"\b(MissingInputException|MissingOutputException|LockException|WorkflowError)\b",
    r"can't open file",
    r"command not found",
    r"^(/bin/)?(ba)?sh: .*No such file or directory",
    r"slurmstepd: error",
    r"CUDA out of memory|oom[-_]kill",
    r"Segmentation fault",
)

#: How a submission names its job: the message of `sbatch`, and that of a script that submits a job and registers it.
SUBMITTED = (re.compile(r"Submitted batch job (\d+)"), re.compile(r"^submitted (\d+) and registered", re.M))


def run_command(argv: Sequence[str], timeout: float = 60.0) -> tuple[int, str]:
    """Run a command, and return its exit status and what it printed.

    A command that cannot start or takes too long gives 255, which is also what ssh returns for an error of its own.
    Error messages are part of the text only if the command failed, so that a warning is not read as an answer.
    """
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 255, str(exc)
    return p.returncode, p.stdout if p.returncode == 0 else p.stdout + p.stderr


class Host:
    """Where the outputs and the scheduler are: this machine, or one that is reached by ssh.

    The `runner` runs the commands. A test can pass one that answers without a second machine.
    """

    def __init__(
        self, name: str | None = None, runner: Callable[[list[str], float], tuple[int, str]] = run_command
    ) -> None:
        self.name, self.runner = name, runner

    def _sh(self, script: str, *args: str) -> str:
        """What a small bash script prints on that machine. In the script, `args` are `$1`, `$2` and so on.

        If it fails, that is `Unanswerable`: a machine that does not answer says nothing about the job.
        """
        command = ["bash", "-c", script, "_", *args]
        if self.name:
            command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", self.name, shlex.join(command)]
        rc, out = self.runner(command, 60.0)
        if rc != 0:
            raise Unanswerable(f"{self.name or 'this machine'}: {out.strip()[:300] or f'exit {rc}'}")
        return out

    def now(self) -> float:
        """The time by the clock of that machine, in seconds since 1970, like the times of its files."""
        return float(self._sh("date +%s").strip()) if self.name else time.time()

    def epoch(self, stamp: str) -> float | None:
        """A time as Slurm writes it, in seconds since 1970, or None if it cannot be read.

        Slurm gives the local time of its machine, so that machine has to convert it.
        """
        try:
            return float(self._sh('date -d "$1" +%s', stamp).strip())
        except (ValueError, Unanswerable):
            return None

    def files(self, pattern: str) -> list[tuple[float, int, str]]:
        """The files and folders that fit the pattern, as (time, size, path).

        The size of a folder is 1 if there is something in it, and 0 if not.
        """
        if not self.name:
            found = []
            for path in sorted(glob.glob(pattern, recursive=True)):
                try:
                    st = os.stat(path)
                    size = int(bool(os.listdir(path))) if os.path.isdir(path) else st.st_size
                except OSError:
                    # A broken link, or a file that was removed while we looked.
                    continue
                found.append((st.st_mtime, size, path))
            return found
        # The same in bash, where every line is a time, a size and a path. With `globstar`, `**` goes through all
        # folders below, and an empty IFS keeps a path with a space in one piece. A Mac has neither `globstar` nor this
        # `stat`, and that must not look like a folder without files.
        script = (
            '{ shopt -s globstar && stat -c %Y /; } > /dev/null 2>&1 || { echo "not a Linux machine"; exit 1; }; '
            "IFS=; for f in $1; do "
            '[ -e "$f" ] || continue; '
            'if [ -d "$f" ]; then s=0; [ -n "$(ls -A "$f")" ] && s=1; else s=$(stat -c %s "$f"); fi; '
            'echo "$(stat -c %Y "$f") $s $f"; done; true'
        )
        out = []
        for line in self._sh(script, pattern).splitlines():
            parts = line.split(" ", 2)
            if len(parts) == 3:
                try:
                    out.append((float(parts[0]), int(parts[1]), parts[2]))
                except ValueError:
                    continue
        return out

    def tail(self, path: str, n: int = TAIL_LINES) -> list[str]:
        """The last lines of a file, or none if it cannot be read."""
        if not self.name:
            try:
                return Path(path).read_text(errors="replace").splitlines()[-n:]
            except OSError:
                return []
        return self._sh('[ -f "$1" ] && tail -n "$2" "$1"; true', path, str(n)).splitlines()

    def sacct(self, jobid: str) -> list[dict[str, str]]:
        """What Slurm knows about each task of the job, as one dict for each. Empty if Slurm has no such job."""
        # -X leaves out the steps within a task, -n the header, and -P puts a | between the fields.
        out = self._sh('sacct -j "$1" -X -n -P -o "$2"', jobid, ",".join(SACCT_FIELDS))
        rows = []
        for line in out.splitlines():
            values = line.split("|")
            if len(values) == len(SACCT_FIELDS):
                rows.append(dict(zip(SACCT_FIELDS, values, strict=True)))
        return rows


# ---- What is there ----


def output_status(host: Host, patterns: Iterable[str], since: float | None, min_files: int = 1) -> list[dict]:
    """One row for each pattern, with a status.

    The status is ok, missing, empty, stale (older than the launch) or short (some are new enough, but fewer than
    `min_files`).
    """
    rows = []
    for pattern in patterns:
        found = host.files(pattern)
        full = [f for f in found if f[1] > 0]
        fresh = [f for f in full if since is None or f[0] >= since - FRESH_SLACK_S]
        if not found:
            status = "missing"
        elif not full:
            status = "empty"
        elif not fresh:
            status = "stale"
        elif len(fresh) < min_files:
            status = "short"
        else:
            status = "ok"
        row = dict(pattern=pattern, status=status, n_matched=len(found), n_fresh=len(fresh), wanted=min_files)
        # A folder that is not there points to a wrong path, so say it.
        if status == "missing":
            parent = os.path.dirname(pattern)
            if parent and not glob.has_magic(parent) and not host.files(parent):
                row["note"] = f"the directory {parent} does not exist"
        rows.append(row)
    return rows


def log_errors(lines: Iterable[str], patterns: Sequence[str] = ERROR_PATTERNS) -> list[str]:
    """The lines that fit one of the patterns, each cut to 300 characters."""
    compiled = [re.compile(p) for p in patterns]
    return [line.strip()[:300] for line in lines if any(c.search(line) for c in compiled)]


def describe(row: dict) -> str:
    """One row of `output_status` in words."""
    text = {
        "missing": "no file there",
        "empty": "file is empty",
        "stale": "file is older than this launch",
        "short": f"{row['n_fresh']} files, {row['wanted']} wanted",
    }.get(row["status"], row["status"])
    return f"{row['pattern']}: {text}" + (f" ({row['note']})" if row.get("note") else "")


def judge(
    state: str, outputs: Iterable[dict], early: Iterable[dict], errors: Sequence[str], detail: str = ""
) -> tuple[str, list[str]]:
    """The verdict and the reasons for it.

    `state` is one of no_job, failed, finished, gone (it ended, and nobody can say how), running and queued.
    """
    bad_out = [describe(r) for r in outputs if r["status"] != "ok"]
    bad_early = [describe(r) for r in early if r["status"] != "ok"]
    # Many tasks can print the same error. Each one is said once, and three are enough.
    seen = [f"error in the log: {e}" for e in list(dict.fromkeys(errors))[:3]]
    if state == "no_job":
        return "fix", [detail or "no job", *bad_out]
    if state == "failed":
        return "fix", [detail or "the job failed", *bad_out, *seen]
    # The job is over, so every file has to be there. If it ended well, an error in the log is only mentioned.
    if state in ("finished", "gone"):
        reasons = [f"expected output: {t}" for t in bad_out + bad_early]
        if state == "gone":
            reasons += seen
        if reasons:
            return "fix", ([detail] if detail else []) + reasons
        return "ok", ([detail] if detail else []) + (
            ["the log shows an error although the job succeeded"] if errors else []
        )
    # A result that is not there yet is no fault. A missing --early file is, and so is an error in the log.
    if state == "running":
        reasons = [f"should exist by now: {t}" for t in bad_early] + seen
        if reasons:
            return "fix", [detail or "the job is still running", *reasons]
        return "running", [detail or "the job is still running"] + [f"not yet: {t}" for t in bad_out]
    if state == "queued":
        return "queued", [detail or "not started"]
    raise ValueError(f"unknown job state {state!r}")


# ---- A job of Slurm ----


def scheduler_state(rows: list[dict[str, str]]) -> tuple[str, str]:
    """The state of a whole job, and a line about its tasks.

    One failed task is enough to call the job failed, whatever the others are doing.
    """
    if not rows:
        return "no_job", "no job: the scheduler has no record of it"
    # Slurm adds words to some states, as in "CANCELLED by 1000", or cuts a long one and puts a + at its end.
    states = [(r["State"].split() or ["UNKNOWN"])[0].rstrip("+") for r in rows]
    count = {s: states.count(s) for s in sorted(set(states))}
    detail = "tasks: " + ", ".join(f"{n} {s}" for s, n in count.items())
    failed = [r for r, s in zip(rows, states, strict=True) if s in BAD]
    if failed:
        return "failed", f"{detail}; exit code {failed[0]['ExitCode']} on {failed[0]['NodeList']}"
    if any(s in LIVE_RUNNING for s in states):
        return "running", detail
    # If some tasks are done and others wait, the job as a whole has started.
    if any(s in LIVE_QUEUED for s in states):
        return ("running" if "COMPLETED" in states else "queued"), detail
    if all(s == "COMPLETED" for s in states):
        return "finished", detail
    # At least one task was cancelled or is in a state that is not listed above, and no other task is still at work.
    return "failed", detail


def log_path(template: str, row: dict) -> str:
    """The path of a task's log, from the pattern for file names that Slurm keeps.

    In it, %A is the job and %a the task of an array, %j the job id, %x the job name, %u the user and %N the node. With
    a width, as in %4a, a number gets zeros in front. A relative path starts in the folder of the job.
    """
    master, _, index = row["JobID"].partition("_")
    values = {
        "A": master,
        "a": index,
        "j": row["JobIDRaw"],
        "x": row["JobName"],
        "u": row["User"],
        "N": row["NodeList"],
        "%": "%",
    }

    def fill(found: re.Match[str]) -> str:
        """The value for one placeholder. Slurm fills up numbers only, and to 10 digits at most."""
        width, value = found[1], values[found[2]]
        return value.zfill(min(int(width), 10)) if width and value.isdecimal() else value

    path = re.sub(r"%(\d*)([AajxuN%])", fill, template)
    return path if os.path.isabs(path) or not path else os.path.join(row["WorkDir"], path)


def watch_slurm(
    host: Host,
    jobid: str,
    expect: Iterable[str],
    early: Iterable[str],
    *,
    after: float = AFTER_S,
    since: float | None = None,
    min_files: int = 1,
    allow_existing: bool = False,
    patterns: Sequence[str] = ERROR_PATTERNS,
    poll: float = 10.0,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict:
    """Watch a job of Slurm until the time is up or the job is over, then judge it."""
    # Ask again every few seconds, also if Slurm does not know the job yet. There is nothing to wait for once the job
    # has failed or finished.
    start = clock()
    while True:
        rows = host.sacct(jobid)
        state, detail = scheduler_state(rows)
        left = after - (clock() - start)
        if left <= 0 or state in ("failed", "finished"):
            break
        sleep(min(poll, left))
    # A file from before the submission belongs to another run.
    if since is None and rows:
        since = host.epoch(rows[0]["Submit"])
    since = None if allow_existing else since
    # Look into the logs, first those of the failed tasks. An array can have very many tasks, so eight have to do.
    order = sorted(rows, key=lambda r: (r["State"].split() or [""])[0] not in BAD)
    logs: list[str] = []
    errors: list[str] = []
    tail: list[str] = []
    for row in order[:8]:
        for key in ("StdErr", "StdOut"):
            path = log_path(row[key], row) if row[key] else ""
            if not path or path in logs:
                continue
            lines = host.tail(path)
            if lines:
                logs.append(path)
                errors += log_errors(lines, patterns)
                tail = tail or lines[-SHOWN_LINES:]
    # Then look for the files, and put everything together.
    outputs = output_status(host, expect, since, min_files)
    early_rows = output_status(host, early, since, 1)
    verdict, reasons = judge(state, outputs, early_rows, errors, detail)
    return dict(
        verdict=verdict,
        reasons=reasons,
        job=dict(kind="slurm", id=jobid, host=host.name, state=state),
        outputs=outputs,
        early=early_rows,
        logs=logs,
        log_errors=errors[:10],
        log_tail=tail,
    )


# ---- A process on this machine ----


def pid_alive(pid: int) -> bool:
    """Whether the process runs. One that has ended and waits for its parent (a zombie) does not."""
    if sys.platform == "win32":
        # There, `os.kill` would not ask about the process but interrupt it.
        raise Unanswerable("--pid does not work on Windows")
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # It runs, but it belongs to somebody else.
        return True
    try:
        return not re.search(r"^State:\s+Z", Path(f"/proc/{pid}/status").read_text(), re.M)
    except OSError:
        # This system has no /proc to ask.
        return True


def _started(pid: int) -> float | None:
    """When a process started, in seconds since 1970, or None if this computer does not say."""
    try:
        # The name of the program is in brackets and can have spaces, so count from behind it. The 20th value from
        # there is the start, in ticks since the computer was switched on (`man 5 proc_pid_stat`).
        ticks = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])
        switched_on = re.search(r"^btime (\d+)", Path("/proc/stat").read_text(), re.M)
    except OSError:
        # macOS has no /proc, but `ps` gives the date. LC_ALL=C is for the names of the days and months in English.
        rc, date = run_command(["env", "LC_ALL=C", "ps", "-o", "lstart=", "-p", str(pid)])
        return time.mktime(time.strptime(date.strip(), "%a %b %d %H:%M:%S %Y")) if rc == 0 else None
    return int(switched_on[1]) + ticks / os.sysconf("SC_CLK_TCK") if switched_on else None


def _local_report(
    host: Host,
    state: str,
    detail: str,
    expect: Iterable[str],
    early: Iterable[str],
    since: float | None,
    min_files: int,
    log: str | None,
    patterns: Sequence[str],
    job: dict[str, Any],
) -> dict:
    """Judge a process, and put the report together. Its log is on this machine, even if the outputs are not."""
    lines = Host().tail(log) if log else []
    errors = log_errors(lines, patterns)
    outputs = output_status(host, expect, since, min_files)
    early_rows = output_status(host, early, since, 1)
    verdict, reasons = judge(state, outputs, early_rows, errors, detail)
    return dict(
        verdict=verdict,
        reasons=reasons,
        job=dict(job, state=state),
        outputs=outputs,
        early=early_rows,
        logs=[log] if log else [],
        log_errors=errors[:10],
        log_tail=lines[-SHOWN_LINES:],
    )


def watch_pid(
    host: Host,
    pid: int,
    expect: Iterable[str],
    early: Iterable[str],
    *,
    after: float = AFTER_S,
    since: float | None = None,
    min_files: int = 1,
    allow_existing: bool = False,
    log: str | None = None,
    patterns: Sequence[str] = ERROR_PATTERNS,
    poll: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict:
    """Watch a process that already runs until the time is up or it is gone, then judge it."""
    # The outputs must not be older than the process.
    if since is None and pid_alive(pid):
        since = _started(pid)
    start = clock()
    while pid_alive(pid) and clock() - start < after:
        sleep(min(poll, max(after - (clock() - start), 0)))
    unknown = "" if since is not None else "; the age of the outputs was not checked"
    if pid_alive(pid):
        state, detail = "running", f"process {pid} is running{unknown}"
    else:
        # Only the parent of a process can ask how it ended, so this is not known.
        state, detail = "gone", f"no process {pid}{unknown}"
    return _local_report(
        host,
        state,
        detail,
        expect,
        early,
        None if allow_existing else since,
        min_files,
        log,
        patterns,
        dict(kind="pid", id=pid),
    )


def _submitted_job(command: Sequence[str], text: str) -> str | None:
    """The id of the scheduler job, if a command that printed this text was a submission."""
    for message in SUBMITTED:
        if found := message.search(text):
            return found.group(1)
    # With --parsable, `sbatch` prints the id alone, or the id, a semicolon and the name of the cluster.
    if "--parsable" in command and any(Path(word).name == "sbatch" for word in command):
        if found := re.match(r"\s*(\d+)", text):
            return found.group(1)
    return None


def watch_command(
    host: Host,
    command: Sequence[str],
    expect: Iterable[str],
    early: Iterable[str],
    *,
    log: str | Path,
    after: float = AFTER_S,
    since: float | None = None,
    min_files: int = 1,
    allow_existing: bool = False,
    patterns: Sequence[str] = ERROR_PATTERNS,
    cwd: str | Path | None = None,
    poll: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict:
    """Start a command, and judge it when the time is up or when it ends.

    It gets a session of its own, so it goes on after this check. If it prints the id of a scheduler job, it was a
    submission, and that job is watched instead.
    """
    if since is None:
        since = host.now()
    start = clock()
    # Start it, with everything it prints going to the log.
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    job: dict[str, Any] = dict(kind="command", command=list(command), log=str(log))
    try:
        with open(log, "w") as fh:
            proc = subprocess.Popen(
                list(command),
                stdout=fh,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                cwd=cwd,
            )
    except OSError as exc:
        return dict(
            verdict="fix",
            reasons=[f"no job: the command could not be started ({exc})"],
            job=dict(job, state="no_job"),
            outputs=output_status(host, expect, since, min_files),
            early=[],
            logs=[str(log)],
            log_errors=[],
            log_tail=[],
        )
    job["pid"] = proc.pid
    # Wait until it ends or the time is up.
    while proc.poll() is None and clock() - start < after:
        sleep(min(poll, max(after - (clock() - start), 0)))
    rc = proc.poll()
    # It ended well. If it was a submission, watch the job for the rest of the time.
    if rc == 0:
        jobid = _submitted_job(command, Path(log).read_text(errors="replace"))
        if jobid:
            report = watch_slurm(
                host,
                jobid,
                expect,
                early,
                after=max(after - (clock() - start), 0),
                since=since,
                min_files=min_files,
                allow_existing=allow_existing,
                patterns=patterns,
                sleep=sleep,
                clock=clock,
            )
            report["job"]["submitted_by"] = list(command)
            return report
    if rc is None:
        state, detail = "running", f"process {proc.pid} is running"
    elif rc == 0:
        state, detail = "finished", "the command exited 0"
    else:
        state, detail = "failed", f"the command exited {rc}"
    return _local_report(
        host, state, detail, expect, early, None if allow_existing else since, min_files, str(log), patterns, job
    )


# ---- The command ----


def render(report: dict, after: float) -> str:
    """The report in words. If something has to be fixed, the names of the logs and the end of one are added."""
    verdict = report["verdict"]
    head = {
        "fix": "RETURN FOR FIXING",
        "ok": "OK",
        "running": "RUNNING (not a pass; check again)",
        "queued": "QUEUED (not a pass; check again)",
        "untestable": "UNTESTABLE (not a pass)",
    }[verdict]
    lines = [f"launchcheck: {head}, checked within {after:g} s"]
    lines += [f"  - {r}" for r in report.get("reasons", [])]
    if verdict == "fix":
        for path in report.get("logs", [])[:4]:
            lines.append(f"  log: {path}")
        lines += [f"    | {t[:200]}" for t in report.get("log_tail", [])]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Watch one job, print what came out, and return the exit status that goes with it."""
    # What follows the two dashes is the command to start. Its options are not ours.
    argv = list(sys.argv[1:] if argv is None else argv)
    command: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, command = argv[:cut], argv[cut + 1 :]
    ap = argparse.ArgumentParser(
        prog="python -m claimcheck.launchcheck",
        description="Start a job or watch one, and say after a minute whether it is running or has written its files.",
        epilog="Put a command to start after `--`.",
    )
    ap.add_argument(
        "--expect",
        action="append",
        required=True,
        help="a file the job has to write; * stands for any text (repeatable)",
    )
    ap.add_argument(
        "--early",
        action="append",
        default=[],
        help="a file that has to be there after the wait, even if the job still runs; * as above",
    )
    ap.add_argument("--min-files", type=int, default=1, help="each --expect needs at least this many files")
    ap.add_argument("--after", type=float, default=AFTER_S, help="seconds to wait before judging (default 60)")
    ap.add_argument("--slurm", help="the number of a Slurm job to watch")
    ap.add_argument("--pid", type=int, help="the number of a process on this computer to watch")
    ap.add_argument("--host", help="the computer with the files and with Slurm, reached by ssh (default: this one)")
    ap.add_argument("--log", help="the log of the job; what a command started here prints is written to it")
    ap.add_argument("--since", type=float, help="ignore files older than this time, in seconds since 1970")
    ap.add_argument(
        "--allow-existing", action="store_true", help="accept files that are older than the start of the job"
    )
    ap.add_argument(
        "--error-pattern",
        action="append",
        default=[],
        help="a regular expression: a line of the log that fits it is an error too (repeatable)",
    )
    ap.add_argument("--report", help="write the full result here as JSON")
    a = ap.parse_args(argv)
    if sum([bool(command), a.slurm is not None, a.pid is not None]) != 1:
        ap.error("give exactly one of: a command after `--`, --slurm JOBID, or --pid PID")
    host = Host(a.host)
    common = dict(
        after=a.after,
        since=a.since,
        min_files=a.min_files,
        allow_existing=a.allow_existing,
        patterns=ERROR_PATTERNS + tuple(a.error_pattern),
    )
    try:
        if a.slurm is not None:
            report = watch_slurm(host, a.slurm, a.expect, a.early, **common)
        elif a.pid is not None:
            report = watch_pid(host, a.pid, a.expect, a.early, log=a.log, **common)
        else:
            log = a.log or os.path.join("logs", f"launch_{time.strftime('%Y%m%d_%H%M%S')}.log")
            report = watch_command(host, command, a.expect, a.early, log=log, **common)
    except Unanswerable as exc:
        # No answer is not a pass, but it is not a fault of the job either.
        report = dict(verdict="untestable", reasons=[str(exc)])
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(json.dumps(report, indent=1))
    print(render(report, a.after))
    return EXIT[report["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
