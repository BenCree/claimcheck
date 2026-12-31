# `binomial_count`: k of n with the exact interval

For "k of n independent samples pass a test", such as "at least half of the 8 ligands are within 0.3 kcal/mol". The
interval is the exact one for a share, and it shows how little a small n can say: 8 of 8 gives [0.631, 1].

## Why not `fraction`

`fraction` has a bootstrap interval. At 8 of 8 every resample is 8 of 8 again, so that interval is [1, 1]. At 7 of 8
it is about [0.625, 1]. A claim "at least 0.75 of the 8 ligands" could then hold only at 8 of 8, and an `unverifiable`
at 7 of 8 would be about the number of ligands and not about the measurement.

`fraction` and `sign_test` still work this way. When all their units gave the same answer and the exact interval would
decide the claim otherwise, `claimcheck.scrutiny` says so (`unanimous_share`). It does not for
`claimed_range = [1, 1]` or `[0, 0]`, which it reads as a count of everything there is.

## What it computes

```toml
[[relationships]]
id = "share_within_0p3"
x = "ligands.w_t030"
y = "ligands.w_t030"          # one-column method: x = y
kind = "value"
method = "binomial_count"
claimed_range = [0.5, 1.0]
resampling_unit = "ligand"    # one row per ligand, or the claim is refused
```

- The column holds 0/1, true/false or yes/no. A missing or non-finite value is dropped and counted (`dropped`). Any
  other value refuses the claim, a number like 0.7 too: the script that writes the column decides what passes.
- One row per `resampling_unit`, because a binomial count needs independent trials. Several rows with one label, such
  as three runs of one ligand, refuse the claim and are named: how they become one answer (the majority, all, any,
  their mean) is your choice. A row with a value and without a label refuses it too. Without a `resampling_unit` every
  row is a trial. claimcheck cannot see whether the units themselves are independent. Ligands of one protein may not
  be.
- The estimate is k / n. The interval is that of Clopper and Pearson (1934), from the 0.025 quantile of
  Beta(k, n - k + 1) to the 0.975 quantile of Beta(k + 1, n - k). The lower end is exactly 0 at k = 0 and the upper
  end exactly 1 at k = n. It holds the true share at least 95% of the time, whatever the share is.
- The p is the exact two-sided binomial p against `p_null`, a share between 0 and 1 that you can set. If you do not,
  it is `claimed` when that lies strictly between 0 and 1 (`claimed = 0.166667` tests a die against 1/6), and 0.5
  otherwise, which includes every `claimed_range`. A `p_null` that is not between 0 and 1, or on another method, is
  refused as a mistake in the claim.
- The verdict compares the interval with `claimed` or `claimed_range`. Nothing is resampled.

The entry of the claim has `n_success`, `n_units`, `n_rows`, `dropped`, `interval = "clopper_pearson"`,
`interval_source`, `p_value`, `p_null`, `p_method`, `ci_lo`, `ci_hi` and `ci_width`. `r_squared` stays empty.

## What an n of 8 or 6 can show

| k of 8 | 95% interval | k of 6 | 95% interval |
|---|---|---|---|
| 8 | [0.631, 1] | 6 | [0.541, 1] |
| 7 | [0.473, 0.997] | 5 | [0.359, 0.996] |
| 6 | [0.349, 0.968] | 4 | [0.223, 0.957] |
| 5 | [0.245, 0.915] | 3 | [0.118, 0.882] |

So `claimed_range = [0.5, 1]` holds only at 8 of 8 (or 6 of 6), and `[0.75, 1]` can never hold at n = 8. The count and
its interval are the result, and the range only decides the word for it. Look at this table before you choose one. A
point `claimed` holds only when the interval is at most 0.5 wide, unless the claim sets `max_ci_width`. In the table
that is at 8 of 8 and at 6 of 6.

## Not for a count of actives in a shortlist

"k of the 7 actives are in the first 50 of 357" is not a claim for `binomial_count`, not even with `p_null` set to
50/357 (0.1401). The actives compete for the same 50 places, so they are not independent trials.
[`topn_recovery`](topn_recovery.md) counts the table of the whole library and gives the exact p.
