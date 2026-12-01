# launchcheck: a launch is not a run

`python -m claimcheck.launchcheck` looks at a job one minute after it was launched and returns it for fixing when there is neither
output where the output should be nor a job working on it.

It exists because two cluster array jobs died after one second, on 2026-11-26, because a script path did not exist on the cluster,
and nothing looked until hours later.

## Use

```bash
# Start a local command detached (it outlives the check), wait 60 s, judge it.
python -m claimcheck.launchcheck --expect 'results/claims.json' --log logs/run.log -- snakemake -c4 all

# Submit and watch in one step. The job id is read from "Submitted batch job N".
python -m claimcheck.launchcheck --host thira --expect '/work/x/*/receipt.json' --min-files 3 -- ssh thira sbatch run.sbatch

# A scheduler job already submitted.
python -m claimcheck.launchcheck --host thira --slurm 117235 --expect '/work/x/*/receipt.json' --min-files 3

# A process already running.
python -m claimcheck.launchcheck --pid 12345 --expect out.json --log run.log
```

`--expect` is required and may be repeated: a check with nothing to look for cannot fail. Quote the pattern so the shell does not
expand it. `--after` changes the 60 s. `--report r.json` writes the full result, with the log tail, for whoever fixes it.

## What comes back

| verdict | exit | meaning |
|---|---|---|
| ok | 0 | the job is over and every expected file is there, non-empty and written by this run |
| fix | 1 | **return for fixing** |
| untestable | 2 | the host or the scheduler could not be asked; never a pass |
| running | 3 | a live job and nothing wrong seen; not a pass, check again |
| queued | 3 | the scheduler has not started it |

A job is returned for fixing when any of these holds:

- it failed (non-zero exit, or a scheduler task in FAILED, TIMEOUT, OUT_OF_MEMORY, NODE_FAIL, or cancelled with nothing left);
- there is no job: the command could not start, or the scheduler has no record of the id;
- it ended and an expected file is missing, empty, older than the launch, or fewer than `--min-files`;
- it is running, a file named with `--early` is not there, or its log shows an error (a traceback, a Snakemake rule error, a file
  that cannot be opened, an out-of-memory kill; `--error-pattern` adds to the list).

One failed task returns an array at once, without waiting for the others.

## A long job has no output after a minute

That alone is not a fault, so a live job with no final output reads `running`. To catch a job that is alive but writing nowhere,
name with `--early` something a healthy run writes at once: its log, a receipt, the output directory. For a job that should be
finished within the minute, give the output itself to `--early` too.

## Limits

- It looks once. It does not replace the acceptance check, which reads what is inside the output (`jobreg.py --check`). A job that
  writes a well-formed file full of failures reads `ok` here.
- `--min-files` counts files matching the pattern, not which tasks wrote them.
- With `--pid` on a process that has already ended, its exit code cannot be known; the outputs and the log decide, and without
  `--since` the age of the outputs is not checked.
- The error patterns are narrow on purpose. A failure that prints none of them while the job stays alive is not seen.
