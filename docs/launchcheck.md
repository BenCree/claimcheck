# launchcheck: did the job really start?

A job can die in its first second, for example on a script path that does not exist, and nobody notices for hours.
`python -m claimcheck.launchcheck` starts a job or watches one, and says after a minute whether it is running or has
written its files.

## Use

```bash
# Start a local command detached (it outlives the check), wait 60 s, judge it.
python -m claimcheck.launchcheck --expect 'results/claims.json' --log logs/run.log -- snakemake -c4 all

# Submit and watch in one step. The job id is read from "Submitted batch job N".
python -m claimcheck.launchcheck --host cluster --expect '/work/x/*/receipt.json' --min-files 3 -- ssh cluster sbatch run.sbatch

# A scheduler job already submitted.
python -m claimcheck.launchcheck --host cluster --slurm 12345 --expect '/work/x/*/receipt.json' --min-files 3

# A process already running.
python -m claimcheck.launchcheck --pid 12345 --expect out.json --log run.log
```

`--expect` is required and may be repeated: a check with nothing to look for cannot fail. Quote the pattern, or the
shell expands it. `--after` changes the 60 s. `--report r.json` writes the full result, with the end of the log, for
whoever fixes the job. The scheduler is Slurm, and `--host` is reached by `ssh`.

## What comes back

| verdict | exit | meaning |
|---|---|---|
| ok | 0 | the job is over, and every expected file is there, not empty and written by this run |
| fix | 1 | the job needs fixing, see below |
| untestable | 2 | the host or the scheduler could not be asked, never a pass |
| running | 3 | a live job and nothing wrong seen, not a pass: check again |
| queued | 3 | the scheduler has not started it |

A job needs fixing when any of these holds:

- It failed: a non-zero exit, or a scheduler task in a state such as `FAILED`, `TIMEOUT` or `OUT_OF_MEMORY`, or
  cancelled with nothing left.
- There is no job: the command could not start, or the scheduler has no record of the id.
- It ended, and an expected file is missing, empty or older than the launch, or there are fewer than `--min-files`.
- It is running, but a file named with `--early` is not there, or its log shows an error (a traceback, a Snakemake
  rule error, a file that cannot be opened, a kill for lack of memory; `--error-pattern` adds to the list).

One failed task returns a whole array at once.

## A long job has no output after a minute

That alone is not a fault, so a live job without its final output reads `running`. To catch a job that is alive but
writes nowhere, name with `--early` something that a healthy run writes at once: its log, a receipt, the output
directory. For a job that should be finished within the minute, give the output itself to `--early` too.

## Limits

- It is for Linux and macOS. On Windows, use it inside WSL. The computer that `--host` names has to run Linux.
- It looks once, and not inside the output. A well-formed file full of failures reads `ok`, so keep a check of your
  own for that.
- `--min-files` counts the files that match the pattern, not which tasks wrote them.
- With `--pid`, nobody can say how the process ended, so the outputs and the log decide. If it had already ended, the
  age of the outputs is only checked with `--since`.
- The error patterns are narrow on purpose. A failure that prints none of them while the job stays alive is not seen.
