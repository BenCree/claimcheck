# Contributing

Questions, bug reports and pull requests are welcome on
[GitHub](https://github.com/BenCree/claimcheck/issues). If you think a verdict is wrong, send the
claim (its `[[relationships]]` block), the line that `relate` printed, and a small CSV file that
shows the problem. Made-up numbers are fine.

## Set up

```bash
pip install -e ".[dev]"
pytest -n 4
```

Run this in a clone, in a virtual environment with Python 3.11 to 3.13 (on a newer one, Snakemake
needs a C compiler). The tests take about two minutes, need no network, and run ruff and mypy too.

Before you commit, `ruff check --fix .` and `ruff format .` repair most of what ruff would complain about. If you
use [pre-commit](https://pre-commit.com), `pre-commit install` does that for you at every commit.

## What a change has to keep

- The core uses only the standard library. A package that another module needs is declared in
  `pyproject.toml`, and a declared package is used.
- Files are written with `claimcheck/_io.py`, so that nobody reads half a file.
- Nothing writes a record of a run, because Snakemake already does.
- No test uses the network. On GitHub a skipped test fails the run, unless `tests/conftest.py` lists it.
- Every module and function has a docstring, and a function with several steps has a comment above each. Write them the
  way you would explain the code to a colleague: plain words, short sentences, and the reason why.

## Add a statistic

1. Write the function in `claimcheck/relate.py`. It returns `None` where the number is not defined.
2. Give it an entry in `METHODS`, below the functions. The entry says its kind, its lowest and highest
   value, what its p is centred on, and which rows must hold enough units. Python refuses an entry that
   leaves one of these out, and `tests/test_methods.py` compares the answers with what the function does.
3. Test it on data where you can work out the answer by hand, and on data that have no answer.
4. Give it a row in the tables of `README.md` and `docs/REFERENCE.md`.
5. If it has both a lowest and a highest value, add half of that range to the list in
   `tests/test_width_limits.py`: an interval that is wider gives no answer.

## Add an output format

Write a function `render(root) -> str` in your own package, and register it in the entry point group
`claimcheck.emitters`. `python -m claimcheck.emit --list` then shows it. Nothing has to change here.

## Renew the shipped results

Some results are in the repository, so that people can look at them without running anything. If you change what a
command writes, make them again and commit what differs. A picture can also differ because your matplotlib is another
version: leave it out then. Every block starts in the root of the clone.

**The toy example**: `results/`, `figures/` and `verdicts.jsonl`. If the verdicts or intervals in it are old,
`tests/test_default_figures.py` fails. No test looks at the other files.

```bash
cd examples/toy
snakemake -c1 --forceall
```

**The rule tests** in `examples/energy_vs_affinity/.tests/`, with copies of what each rule reads and writes. If a rule
writes something else now, `tests/test_snakemake_rules.py` fails. Snakemake keeps a test that is there, so remove them
first. It writes `"python"` into them and makes the copies read-only, and the last two commands change that. On macOS,
write `sed -i ''` here and below.

```bash
cd examples/energy_vs_affinity
snakemake -c1 --forceall
rm -r .tests
snakemake --generate-unit-tests
sed -i 's/"python",/sys.executable,/' .tests/unit/test_*.py
chmod -R u+w .tests
```

**The notebooks** of tutorials T002, T003 and T004, which are stored with their output. No test compares it. This needs
`pip install jupyterlab`, and opens the dashboard in your browser. The `sed` takes the path of your clone out.

```bash
for t in tutorials/T00[234]_*; do
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.record_timing=False $t/tutorial.ipynb
  sed -i "s|$PWD|<repo>|g" $t/tutorial.ipynb
done
```

**The PDF** of the first tutorial, `model_answer_dashboard.pdf`. No test looks at it. It holds the date, so it differs
every time: commit it only when its content has changed.

```bash
cd tutorials/T001_loaded_dice_and_claims/model_answer
snakemake -c1 --forceall
```

**The digests of the default figures**, only when a new look is wanted:
`CLAIMCHECK_UPDATE_GOLDEN=1 pytest tests/test_figures_default_look.py`.

What the documents quote from a command was copied by hand, and no command renews it.

## Before you open a pull request

Say so if a verdict, a threshold, a message or a key changes: people compare results.
