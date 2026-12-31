# For AI agents

People can read this too, but the [README](README.md) and [CONTRIBUTING](CONTRIBUTING.md) are written for them.
What those two ask of people, they ask of you.

## When you use claimcheck

- Write a claim into `context.toml` before you look at its data. Once you have seen the result, the claim stays
  as it is, and a better one gets a new `id`. `verdicts.jsonl` keeps what every claim said, and an edited one is
  reported as `changed_claim`.
- Take every number from a file that claimcheck wrote. Do not work out a verdict yourself, and do not quote a
  number from memory.
- `unverifiable` is never a pass. Say what is missing: a unit, more independent samples, a narrower question.
- Name in `resampling_unit` the column that your rows are independent across: the compound, the batch, the target.
- Put a claim with a known answer and a random control beside the claims that you care about.
- Over MCP, begin with `claimcheck_get_schema` and `claimcheck_get_context`, so that you do not guess any key. Then
  `claimcheck_validate`, `claimcheck_run_snakemake` and `claimcheck_get_verdicts`, in this order.
- In tutorial 1, do not open `dice_lab.py`, `SEALED_ANSWER_KEY.md` or `model_answer/` before you have an answer.

## When you change claimcheck

- `pytest -n 4` has to pass before you say that you are done. It runs ruff and mypy as well.
- Two agents never write to the same file at the same time.
- In the pages of the dashboard, send a `POST` with `ccPost(path, body)`, which adds the token. A new route never
  takes a path, a command option or an address from the request.
- A dashboard page that is written to a file may be published. So it holds no token, no setting of the server, no
  absolute path and no host name.
