# Tutorial 1: find the loaded dice

Ten six-sided dice, `die_01` to `die_10`, can be rolled on `felt` or on `glass`. Which of them are loaded, on which
surface, and by how much?

You roll them, or an AI assistant does it for you, and write down numerical claims. `claimcheck` recomputes every
claim from the rolls and says that it holds (`agrees`), that it is wrong (`refuted`), or that the data cannot tell
(`unverifiable`). Tutorials 2 to 4 do the same with real measurements from the COVID Moonshot.

## The question

Start from the claim that every die is fair on both surfaces, and write it down before you look: the mean is 3.500, a
six comes up with probability 1/6 (0.166667), and there is no difference between the surfaces or between two dice.

A complete answer says:

1. Which dice are loaded, and that the others agree with a mean of 3.5.
2. On which surface. `mean_diff` on `is_glass` says whether the surface changes the mean. `pool_check` does not say it:
   with `protocol = "surface"` it is refuted for every die, because rolls on two surfaces may never be pooled.
3. By how much, with a 95% interval: `mean_diff` for the mean, `fraction` or `binomial_count` for the share of sixes.
4. That the check itself works: a known answer (`face` against its copy `face_copy`, `claimed = 1.0`) and a control
   (`mean_diff` between two fair dice, `claimed = 0.0`).

## What you may do

There are two functions, both in `dice_lab.py`:

1. `roll_dice(die_ids, n_sessions=10, rolls_per_session=10, surface="felt", seed=20261202,
   out_csv="data/...", per_die_dir=None)` rolls one to three different dice together, on `"felt"`, `"glass"` or
   `"both"`. The same `seed` gives the same rolls again, so take another one for every new experiment. With
   `per_die_dir="data/per_die"` it also writes one file for each die, `<die_id>_<surface>.csv`.
2. `get_dice_statistics(csv_path)` returns the counts, the means and the share of sixes for each die. These are not
   verdicts.

The file has one row for each roll, and the columns that the claims need:

| column | what it is |
|---|---|
| `session` | `S01`, `S02` and so on, or `F_S01` and `G_S01` with `surface="both"`. Rolls of one session are not independent, so this is the `resampling_unit` |
| `roll_id`, `surface`, `die_id` | the roll, where it was rolled, and the die |
| `face`, `face_copy` | the number that came up, and a copy of it for the known answer (`pearson`, `claimed = 1.0`) |
| `is_six` | 1 for a six |
| `is_glass` | 1 on `glass`, for a `mean_diff` between the surfaces |
| `is_first_die` | 1 for the first of the `die_ids`, for a `mean_diff` between two dice |

Ten sessions (100 rolls of a die) are only a pilot. A slightly loaded die can pass as fair there, because the interval
is wide and 3.5 still lies in it. So roll about 60 sessions before you call a die fair. The tabletop also tilts a
little in each session, which favours some faces. Dice that are rolled together share the tilt, so it cancels in their
`mean_diff`.

Do not read `_HIDDEN_WEIGHTS` in `dice_lab.py`, `SEALED_ANSWER_KEY.md` or `model_answer/` before you have your answer.

## Run it

### 1. Install

With `pip`, on Python 3.11 to 3.13 (on a newer one, Snakemake needs a C compiler):

```bash
git clone https://github.com/BenCree/claimcheck.git && \
  cd claimcheck && \
  python3 -m venv .venv && \
  source .venv/bin/activate && \
  python --version && \
  pip install -e ".[figures,graph]" snakemake && \
  cd tutorials/T001_loaded_dice_and_claims && \
  python --version
```

With [`uv`](https://docs.astral.sh/uv/), write `uv venv` for `python3 -m venv .venv`, and `uv pip install` for
`pip install`.

With `mamba` ([how to get it](../README.md#with-mamba)):

```bash
git clone https://github.com/BenCree/claimcheck.git && \
  cd claimcheck && \
  mamba env create -f tutorials/environment.yml && \
  mamba activate claimcheck-tutorials && \
  cd tutorials/T001_loaded_dice_and_claims && \
  python --version
```

### 2. Start the dashboard

```bash
python start_tutorial.py --connect-mcp
```

This makes the first files, connects Claude Code to `claimcheck` in this clone, and serves the dashboard at
`http://127.0.0.1:8765/`. Leave the terminal open. To throw away all rolls and claims and start over, run
`python start_tutorial.py --reset`.

### 3. Start the assistant

To roll the dice yourself, go to [step 5](#5-other-ways-to-do-it). For an assistant, open a second terminal (if you
installed with `mamba`, write `mamba activate claimcheck-tutorials` for the `source` command):

```bash
cd /path/to/claimcheck/tutorials/T001_loaded_dice_and_claims && \
  source ../../.venv/bin/activate && \
  claude
```

If you left out `--connect-mcp`, run this in the same folder before you start `claude`:

```bash
claude mcp add -s local claimcheck --env PYTHONPATH="$PWD/../.." -- "$(which python)" -m claimcheck.mcp_server "$PWD"
```

For Claude Desktop, copy the `mcpServers` block that the start script prints into `claude_desktop_config.json`.

Then give it this task:

> Find out which of the ten six-sided dice (`die_01` to `die_10`) are loaded, on which surface (`felt` or `glass`),
> and by how much. At most 3 dice can be rolled at once. Use only the `claimcheck` MCP tools:
> `claimcheck_get_schema`, `claimcheck_get_context`, `claimcheck_roll_dice`, `claimcheck_get_dice_statistics`,
> `claimcheck_register_claim`, `claimcheck_remove_claim`, `claimcheck_validate`, `claimcheck_run_snakemake`,
> `claimcheck_get_verdicts`, `claimcheck_list_questions`, `claimcheck_propose_experiment`,
> `claimcheck_build_dashboard` and `claimcheck_grade`.
>
> 1. Call `claimcheck_get_schema` and `claimcheck_get_context` first, to see the methods, the keys they need, and
>    what is in `context.toml`.
> 2. Roll all ten dice on `felt` and on `glass`. `n_sessions=10` is only a pilot, in which a slightly loaded die can
>    pass as fair. Use `n_sessions=60` before you call a die fair, and another `seed` for every new experiment.
> 3. Do not pool `felt` and `glass`. To see that the check forbids it, roll a die with `surface="both"` and register a
>    `pool_check` claim (`group = "session"`, `protocol = "surface"`, `claimed = 1`). It is refuted for every die, so
>    it does not say which one is loaded.
> 4. Measure how strongly a die is loaded with `mean_diff` on the columns `is_glass` and `is_first_die`
>    (`claimed = 0.0`, `resampling_unit = "session"`), and with `fraction` (`resampling_unit = "session"`,
>    `claimed = 0.166667`) or `binomial_count` (`claimed = 0.166667`, with `rolls_per_session = 1`). Add a control, a
>    `mean_diff` between two fair dice (`claimed = 0.0`), and a known answer, `pearson` on `face` and `face_copy`
>    (`claimed = 1.0`).
> 5. Check with `claimcheck_validate`, run `claimcheck_run_snakemake`, read `claimcheck_get_verdicts` and
>    `claimcheck_list_questions`, write follow-up experiments down with `claimcheck_propose_experiment`, and look at
>    `claimcheck_grade`. Do not write scripts of your own, and do not read `dice_lab.py`, `SEALED_ANSWER_KEY.md` or
>    `model_answer/`.

### 4. Watch

Reload the page after each run. Every claim has a figure, an interval and a verdict, and the
open questions stand below.

### 5. Other ways to do it

- Do it by hand. Open a second terminal as in step 3, without the line `claude`, and roll a die:
  ```bash
  python -c 'from dice_lab import roll_dice; roll_dice("die_01", out_csv="data/first.csv")'
  ```
  Put this at the end of `context.toml`:
  ```toml
  [[datasets]]
  id = "first"
  origin = "computed"
  files = ["data/first.csv"]

  [[variables]]
  dataset = "first"
  name = "face"
  unit = "1"

  [[relationships]]
  id = "D01_die_01_fair_felt"
  x = "first.face"
  y = "first.face"
  kind = "value"
  method = "mean"
  claimed = 3.5
  resampling_unit = "session"
  ```
  Then `python -m claimcheck.relate .` prints the verdict, and `[REFRESH DASHBOARD]` shows it on the page. Every
  further claim is another `[[relationships]]` block with an `id` of its own.
- Ask a model from the command line, without MCP:
  ```bash
  ANTHROPIC_API_KEY="<your-key>" PYTHONPATH="$PWD/../.." python -m claimcheck.propose . --llm
  ```
- Use the notebook, which needs Jupyter:
  ```bash
  jupyter lab tutorial.ipynb
  ```

### 6. Compare

When all your claims have a verdict, open `SEALED_ANSWER_KEY.md` and `model_answer/model_answer_dashboard.pdf`.
