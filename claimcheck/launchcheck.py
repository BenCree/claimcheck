"""Check a launched job one minute later and return it for fixing when there is neither output nor a job working on it.

    # start a local command detached, wait, then judge it
    python -m claimcheck.launchcheck --expect 'results/claims.json' -- snakemake -c4 all

    # a scheduler job, outputs on another host
    python -m claimcheck.launchcheck --host thira --slurm 117235 --expect '/work/x/r3/*/receipt.json' --min-files 3

    # submit and watch in one step: the job id is read from "Submitted batch job N"
    python -m claimcheck.launchcheck --host thira --expect '/work/x/out.json' -- ssh thira sbatch run.sbatch

    # a process that is already running
    python -m claimcheck.launchcheck --pid 12345 --expect out.json --log run.log

Why: two cluster array jobs died after one second because a script path did not exist there, and nothing looked until hours
later (2026-11-26). A launch is not a run.

VERDICTS AND EXIT CODES
  ok          0  the job is over and every --expect pattern has a non-empty file written by this run
  fix         1  RETURN FOR FIXING. Any of: the job failed; there is no job; it ended and an expected output is missing, empty or
                 older than the launch; a file named with --early is not there while the job runs; the log shows an error
  untestable  2  the scheduler or the host could not be asked. Never a pass
  running     3  a live job and nothing wrong seen. Not a pass: check again
  queued      3  the scheduler has not started it

A long job has no final output after a minute and that alone is not a fault. Name with --early whatever a healthy run writes at
once (its log, a receipt, the output directory). For a short job, give the output itself to --early as well.

Needs only the standard library; `ssh`, `sacct` and `bash` are used as commands where a host or a scheduler is named.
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
from pathlib import Path
from typing import Any

AFTER_S = 60.0
FRESH_SLACK_S = 2.0
TAIL_LINES = 200
SHOWN_LINES = 15
EXIT = {"ok": 0, "fix": 1, "untestable": 2, "running": 3, "queued": 3}

LIVE_RUNNING = {"RUNNING", "COMPLETING", "SUSPENDED", "RESIZING", "STAGE_OUT"}
LIVE_QUEUED = {"PENDING", "REQUEUED", "CONFIGURING"}
BAD = {"FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "PREEMPTED"}
SACCT_FIELDS = ["JobID", "JobIDRaw", "State", "ExitCode", "Submit", "StdOut", "StdErr", "WorkDir", "JobName", "User", "NodeList"]

#: Lines that mean something broke. Deliberately narrow: a match returns the job to whoever launched it.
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
SUBMITTED = (re.compile(r"Submitted batch job (\d+)"), re.compile(r"^submitted (\d+) and registered", re.M))


class Unanswerable(RuntimeError):
    """The host or the scheduler could not be asked. Not a verdict on the job."""


def run_command(argv, timeout: float = 60.0):
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 255, str(exc)
    return p.returncode, p.stdout if p.returncode == 0 else p.stdout + p.stderr


class Host:
    """Where the outputs and the scheduler are: this machine, or one reached by ssh."""

    def __init__(self, name: str | None = None, runner=run_command):
        self.name, self.runner = name, runner

    def _sh(self, script: str, *args: str) -> str:
        command = ["bash", "-c", script, "_", *args]
        if self.name:
            command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", self.name, shlex.join(command)]
        rc, out = self.runner(command, 60.0)
        if rc != 0:
            raise Unanswerable(f"{self.name or 'this machine'}: {out.strip()[:300] or f'exit {rc}'}")
        return out

    def now(self) -> float:
        return float(self._sh("date +%s").strip()) if self.name else time.time()

    def epoch(self, stamp: str):
        try:
            return float(self._sh('date -d "$1" +%s', stamp).strip())
        except (ValueError, Unanswerable):
            return None

    def files(self, pattern: str):
        """[(mtime, size, path)] for everything the pattern matches. A directory's size is 1 when it holds anything, else 0."""
        if not self.name:
            found = []
            for path in sorted(glob.glob(pattern, recursive=True)):
                try:
                    st = os.stat(path)
                    size = int(bool(os.listdir(path))) if os.path.isdir(path) else st.st_size
                except OSError:
                    continue
                found.append((st.st_mtime, size, path))
            return found
        script = ('compgen -G "$1" | while IFS= read -r f; do '
                  '[ -e "$f" ] || continue; '
                  'if [ -d "$f" ]; then s=0; [ -n "$(ls -A "$f")" ] && s=1; else s=$(stat -c %s "$f"); fi; '
                  'echo "$(stat -c %Y "$f") $s $f"; done; true')
        out = []
        for line in self._sh(script, pattern).splitlines():
            parts = line.split(" ", 2)
            if len(parts) == 3:
                try:
                    out.append((float(parts[0]), int(parts[1]), parts[2]))
                except ValueError:
                    continue
        return out

    def tail(self, path: str, n: int = TAIL_LINES):
        if not self.name:
            try:
                return Path(path).read_text(errors="replace").splitlines()[-n:]
            except OSError:
                return []
        return self._sh('[ -f "$1" ] && tail -n "$2" "$1"; true', path, str(n)).splitlines()

    def sacct(self, jobid: str):
        """One dict per task of the job. Empty means the scheduler has no such job."""
        out = self._sh('sacct -j "$1" -X -n -P -o "$2"', jobid, ",".join(SACCT_FIELDS))
        rows = []
        for line in out.splitlines():
            values = line.split("|")
            if len(values) == len(SACCT_FIELDS):
                rows.append(dict(zip(SACCT_FIELDS, values, strict=True)))
        return rows


# ------------------------------------------------------------------------------------------------------------ what is there
def output_status(host: Host, patterns, since, min_files: int = 1):
    """One row per pattern: ok, missing, empty, stale (older than the launch) or short (fewer than `min_files`)."""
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
        if status == "missing":
            parent = os.path.dirname(pattern)
            if parent and not glob.has_magic(parent) and not host.files(parent):
                row["note"] = f"the directory {parent} does not exist"
        rows.append(row)
    return rows


def log_errors(lines, patterns=ERROR_PATTERNS):
    compiled = [re.compile(p) for p in patterns]
    return [line.strip()[:300] for line in lines if any(c.search(line) for c in compiled)]


def describe(row: dict) -> str:
    text = {"missing": "no file there", "empty": "file is empty", "stale": "file is older than this launch",
            "short": f"{row['n_fresh']} files, {row['wanted']} wanted"}.get(row["status"], row["status"])
    return f"{row['pattern']}: {text}" + (f" ({row['note']})" if row.get("note") else "")


def judge(state: str, outputs, early, errors, detail: str = ""):
    """(verdict, reasons). `state` is one of no_job, failed, finished, gone (ended, exit code unknown), running, queued."""
    bad_out = [describe(r) for r in outputs if r["status"] != "ok"]
    bad_early = [describe(r) for r in early if r["status"] != "ok"]
    seen = [f"error in the log: {e}" for e in list(dict.fromkeys(errors))[:3]]          # one line per distinct error
    if state == "no_job":
        return "fix", [detail or "no job"] + bad_out
    if state == "failed":
        return "fix", [detail or "the job failed"] + bad_out + seen
    if state in ("finished", "gone"):
        reasons = [f"expected output: {t}" for t in bad_out + bad_early]
        if state == "gone":
            reasons += seen
        if reasons:
            return "fix", ([detail] if detail else []) + reasons
        return "ok", ([detail] if detail else []) + (["the log shows an error although the job succeeded"] if errors else [])
    if state == "running":
        reasons = [f"should exist by now: {t}" for t in bad_early] + seen
        if reasons:
            return "fix", [detail or "the job is still running"] + reasons
        return "running", [detail or "the job is still running"] + [f"not yet: {t}" for t in bad_out]
    if state == "queued":
        return "queued", [detail or "not started"]
    raise ValueError(f"unknown job state {state!r}")


# ------------------------------------------------------------------------------------------------------------------- slurm
def scheduler_state(rows):
    """(state, detail) for all the tasks of a job. A failed task returns the job at once, whatever the others are doing."""
    if not rows:
        return "no_job", "no job: the scheduler has no record of it"
    states = [(r["State"].split() or ["UNKNOWN"])[0].rstrip("+") for r in rows]
    count = {s: states.count(s) for s in sorted(set(states))}
    detail = "tasks: " + ", ".join(f"{n} {s}" for s, n in count.items())
    failed = [r for r, s in zip(rows, states, strict=True) if s in BAD]
    if failed:
        return "failed", f"{detail}; exit code {failed[0]['ExitCode']} on {failed[0]['NodeList']}"
    if any(s in LIVE_RUNNING for s in states):
        return "running", detail
    if any(s in LIVE_QUEUED for s in states):
        return ("running" if "COMPLETED" in states else "queued"), detail
    if all(s == "COMPLETED" for s in states):
        return "finished", detail
    return "failed", detail                      # cancelled or unknown with nothing left working on it


def log_path(template: str, row: dict) -> str:
    """Fill the scheduler's file name pattern (%A %a %j %x %u %N) for one task."""
    master, _, index = row["JobID"].partition("_")
    values = {"A": master, "a": index, "j": row["JobIDRaw"], "x": row["JobName"], "u": row["User"], "N": row["NodeList"], "%": "%"}
    path = re.sub(r"%\d*([AajxuN%])", lambda m: values[m.group(1)], template)
    return path if os.path.isabs(path) or not path else os.path.join(row["WorkDir"], path)


def watch_slurm(host: Host, jobid: str, expect, early, *, after=AFTER_S, since=None, min_files=1, allow_existing=False,
                patterns=ERROR_PATTERNS, poll=10.0, sleep=time.sleep, clock=time.monotonic):
    start = clock()
    while True:
        rows = host.sacct(jobid)
        state, detail = scheduler_state(rows)
        left = after - (clock() - start)
        if left <= 0 or state in ("failed", "finished"):
            break
        sleep(min(poll, left))
    if since is None and rows:
        since = host.epoch(rows[0]["Submit"])
    since = None if allow_existing else since
    order = sorted(rows, key=lambda r: (r["State"].split() or [""])[0] not in BAD)          # failed tasks first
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
    outputs = output_status(host, expect, since, min_files)
    early_rows = output_status(host, early, since, 1)
    verdict, reasons = judge(state, outputs, early_rows, errors, detail)
    return dict(verdict=verdict, reasons=reasons, job=dict(kind="slurm", id=jobid, host=host.name, state=state),
                outputs=outputs, early=early_rows, logs=logs, log_errors=errors[:10], log_tail=tail)


# ------------------------------------------------------------------------------------------------------------------- local
def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        return not re.search(r"^State:\s+Z", Path(f"/proc/{pid}/status").read_text(), re.M)
    except OSError:
        return True


def _local_report(host, state, detail, expect, early, since, min_files, log, patterns, job):
    lines = Host().tail(log) if log else []
    errors = log_errors(lines, patterns)
    outputs = output_status(host, expect, since, min_files)
    early_rows = output_status(host, early, since, 1)
    verdict, reasons = judge(state, outputs, early_rows, errors, detail)
    return dict(verdict=verdict, reasons=reasons, job=dict(job, state=state), outputs=outputs, early=early_rows,
                logs=[log] if log else [], log_errors=errors[:10], log_tail=lines[-SHOWN_LINES:])


def watch_pid(host: Host, pid: int, expect, early, *, after=AFTER_S, since=None, min_files=1, allow_existing=False, log=None,
              patterns=ERROR_PATTERNS, poll=1.0, sleep=time.sleep, clock=time.monotonic):
    if since is None and pid_alive(pid):
        try:
            since = os.stat(f"/proc/{pid}").st_ctime
        except OSError:
            since = None
    start = clock()
    while pid_alive(pid) and clock() - start < after:
        sleep(min(poll, max(after - (clock() - start), 0)))
    if pid_alive(pid):
        state, detail = "running", f"process {pid} is running"
    else:
        state, detail = "gone", f"no process {pid}" + ("" if since is not None else "; the age of the outputs was not checked")
    return _local_report(host, state, detail, expect, early, None if allow_existing else since, min_files, log, patterns,
                         dict(kind="pid", id=pid))


def watch_command(host: Host, command, expect, early, *, log, after=AFTER_S, since=None, min_files=1, allow_existing=False,
                  patterns=ERROR_PATTERNS, cwd=None, poll=1.0, sleep=time.sleep, clock=time.monotonic):
    """Start `command` in its own session, so it outlives this check, and judge it after `after` seconds or when it ends.
    A command that prints a scheduler job id is a submission: the scheduler job is then what is judged."""
    if since is None:
        since = host.now()
    start = clock()
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    job: dict[str, Any] = dict(kind="command", command=list(command), log=str(log))
    try:
        with open(log, "w") as fh:
            proc = subprocess.Popen(list(command), stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    start_new_session=True, cwd=cwd)
    except OSError as exc:
        return dict(verdict="fix", reasons=[f"no job: the command could not be started ({exc})"], job=dict(job, state="no_job"),
                    outputs=output_status(host, expect, since, min_files), early=[], logs=[str(log)], log_errors=[], log_tail=[])
    job["pid"] = proc.pid
    while proc.poll() is None and clock() - start < after:
        sleep(min(poll, max(after - (clock() - start), 0)))
    rc = proc.poll()
    if rc == 0:
        text = Path(log).read_text(errors="replace")
        found = next((m for rx in SUBMITTED for m in [rx.search(text)] if m), None)
        if found is None and "--parsable" in command and any(Path(tok).name == "sbatch" for tok in command):
            found = re.match(r"\s*(\d+)", text)
        if found:
            report = watch_slurm(host, found.group(1), expect, early, after=max(after - (clock() - start), 0), since=since,
                                 min_files=min_files, allow_existing=allow_existing, patterns=patterns, sleep=sleep,
                                 clock=clock)
            report["job"]["submitted_by"] = list(command)
            return report
    if rc is None:
        state, detail = "running", f"process {proc.pid} is running"
    elif rc == 0:
        state, detail = "finished", "the command exited 0"
    else:
        state, detail = "failed", f"the command exited {rc}"
    return _local_report(host, state, detail, expect, early, None if allow_existing else since, min_files, str(log), patterns, job)


# ----------------------------------------------------------------------------------------------------------------- command
def render(report: dict, after: float) -> str:
    verdict = report["verdict"]
    head = {"fix": "RETURN FOR FIXING", "ok": "OK", "running": "RUNNING (not a pass; check again)",
            "queued": "QUEUED (not a pass; check again)", "untestable": "UNTESTABLE (not a pass)"}[verdict]
    lines = [f"launchcheck: {head}, checked within {after:g} s"]
    lines += [f"  - {r}" for r in report.get("reasons", [])]
    if verdict == "fix":
        for path in report.get("logs", [])[:4]:
            lines.append(f"  log: {path}")
        lines += [f"    | {t[:200]}" for t in report.get("log_tail", [])]
    return "\n".join(lines)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    command = []
    if "--" in argv:
        cut = argv.index("--")
        argv, command = argv[:cut], argv[cut + 1:]
    ap = argparse.ArgumentParser(prog="python -m claimcheck.launchcheck", description=__doc__.split("\n", 1)[0],
                                 epilog="Put a command to start after `--`.")
    ap.add_argument("--expect", action="append", required=True, help="glob the finished job must have written (repeatable)")
    ap.add_argument("--early", action="append", default=[], help="glob that must exist by the check even if still running")
    ap.add_argument("--min-files", type=int, default=1, help="each --expect needs at least this many files")
    ap.add_argument("--after", type=float, default=AFTER_S, help="seconds to wait before judging (default 60)")
    ap.add_argument("--slurm", help="scheduler job id to check")
    ap.add_argument("--pid", type=int, help="local process id to check")
    ap.add_argument("--host", help="host holding the outputs and the scheduler, reached by ssh")
    ap.add_argument("--log", help="log of the job; where a launched command's output goes")
    ap.add_argument("--since", type=float, help="outputs older than this epoch time do not count")
    ap.add_argument("--allow-existing", action="store_true", help="accept outputs older than the launch")
    ap.add_argument("--error-pattern", action="append", default=[], help="further regex that marks a log line as an error")
    ap.add_argument("--report", help="write the full result here as JSON")
    a = ap.parse_args(argv)
    if sum([bool(command), a.slurm is not None, a.pid is not None]) != 1:
        ap.error("give exactly one of: a command after `--`, --slurm JOBID, or --pid PID")
    host = Host(a.host)
    common = dict(after=a.after, since=a.since, min_files=a.min_files, allow_existing=a.allow_existing,
                  patterns=ERROR_PATTERNS + tuple(a.error_pattern))
    try:
        if a.slurm is not None:
            report = watch_slurm(host, a.slurm, a.expect, a.early, **common)
        elif a.pid is not None:
            report = watch_pid(host, a.pid, a.expect, a.early, log=a.log, **common)
        else:
            log = a.log or os.path.join("logs", f"launch_{time.strftime('%Y%m%d_%H%M%S')}.log")
            report = watch_command(host, command, a.expect, a.early, log=log, **common)
    except Unanswerable as exc:
        report = dict(verdict="untestable", reasons=[str(exc)])
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(json.dumps(report, indent=1))
    print(render(report, a.after))
    return EXIT[report["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
