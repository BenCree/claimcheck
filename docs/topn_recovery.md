# `topn_recovery`: k of the K actives are in the shortlist, with the exact hypergeometric p

How many of the known binders made it into the shortlist, and is that more than chance? claimcheck counts both from
the table of the whole library.

```toml
[[relationships]]
id = "S3_actives_in_top50"
x = "screen.is_hit"            # the LABEL: 0/1, true/false or yes/no
y = "screen.in_top50"          # the SHORTLIST indicator, written by the rule that cut the list
kind = "value"
method = "topn_recovery"
claimed_range = [0.3, 1.0]
resampling_unit = "compound"   # one row per compound, the WHOLE library
```

## Why not `binomial_count`

Take 7 actives among 357 compounds, and a shortlist of 50. `binomial_count` on a table of the 7 actives answers
another question, for two reasons:

- It compares with 0.5 unless you say otherwise. The chance share is the shortlist over the library, 50 / 357 =
  0.1401. Against 0.5, 0 of 7 has p = 0.016 although a third of all random lists give it (probability 0.344), and
  4 of 7 has p = 1.0 although the chance of 4 or more is 0.0087.
- It takes the actives as independent. They compete for the same 50 places, so by chance their number is
  hypergeometric (drawing without putting back) and not binomial. A binomial tail at 0.1401 is too large by 3% at 3 of
  7, 8% at 4 of 7 and 46% at 7 of 7.

| k of 7 in the first 50 of 357 | `binomial_count` p (against 0.5) | binomial P(X >= k) at 0.1401 | exact hypergeometric P(X >= k) |
|---|---|---|---|
| 0 | 0.0156 | 1.0000 | 1.0000 |
| 1 | 0.1250 | 0.6522 | 0.6556 |
| 2 | 0.4531 | 0.2558 | 0.2551 |
| 3 | 1.0000 | 0.0620 | 0.0602 |
| 4 | 1.0000 | 0.0094 | 0.0087 |
| 5 | 0.4531 | 0.00088 | 0.00076 |
| 6 | 0.1250 | 0.000046 | 0.000036 |
| 7 | 0.0156 | 0.0000011 | 0.0000007 |

## What it computes

Give it the whole library, not only the actives. It counts four numbers in it: `n_actives` (K), `n_shortlist` (N),
`n_library` (M) and `n_success` (k, both). You declare none of them, because nothing could check a size that a claim
only states.

- `x` is the label and `y` says who is on the shortlist, as in `roc_auc` and `bedroc`. In `f1` it is the other way
  round. Both columns hold 0/1, true/false or yes/no. A row without one of the two is dropped and counted. Any other
  value refuses the claim, a number like 0.7 too: the script that writes the table cuts the list.
- One row per `resampling_unit`. A compound with several rows refuses the claim and is named, because which of its
  poses counts is your choice.
- The estimate is k / K, the share of the actives that were found. `enrichment_factor` is this share over the chance
  share N / M (`p_null`). `max_share` is min(1, N / K), the most that a shortlist of this size can find.
- `p_enrichment` is the exact chance of k or more, which is Fisher's exact test, one-sided. `p_depletion` is the
  chance of k or fewer. `p_value` is twice the smaller of the two, at most 1, as for `sign_test`. The two-sided p of
  `scipy.stats.fisher_exact` can differ: it adds up all tables that are no more likely than yours.
- The verdict compares the interval with `claimed` or `claimed_range`. Nothing is resampled.

If you swap the two columns, the p stays the same, but the estimate becomes k / N, which is precision and not recall.
The four counts show it.

The claim is `unverifiable` when `x` and `y` are the same column, when the library has no active or no inactive, and
when the shortlist holds nothing or everything.

## What the interval means when the trials are not independent

The interval is that of Clopper and Pearson for k of K. It is about the share of the actives that this score puts on
the list on average, for actives like yours and for this library. It is made for independent trials, and the actives
are not: each one on the list makes it harder for the others. So the count varies less than a binomial count, and the
interval is too wide rather than too narrow.

How much, was simulated ([the table](screening_metrics_study.md)). Over 25 designs (7 of 357 with shortlists of 50 and
18, 30 of 1,500 with 75, 40 of 200 with 50, 20 of 100 with 10; scores from chance to strong; 20,000 screens each) the
95% interval held the true share in 0.959 to 1.000 of the screens. The variance of the count was 0.09 to 0.98 of the
binomial one, and lowest where the shortlist was small against the number of actives. Before the run it was written
down that a coverage below 0.93 in any design would rule this interval out.

The interval does not say whether k is more than chance. `p_enrichment` does, and chance is N / M, not 0. It also says
nothing about another library, because the share depends on the decoys. So show how well the decoys match, as for an
[AUC](roc_auc.md#reading-it).

## What 7 actives can show

| k of 7 | 95% interval | excludes the chance share 0.1401 |
|---|---|---|
| 0 | [0.000, 0.410] | no |
| 1 | [0.004, 0.579] | no |
| 2 | [0.037, 0.710] | no |
| 3 | [0.099, 0.816] | no |
| 4 | [0.184, 0.901] | yes |
| 5 | [0.290, 0.963] | yes |
| 6 | [0.421, 0.996] | yes |
| 7 | [0.590, 1.000] | yes |

So `claimed_range = [0.3, 1.0]` holds at 6 or 7 of 7, is `unverifiable` at 5 or fewer, and is never refuted. Look at
this table before you choose a range. A point `claimed` holds only when the interval is at most 0.5 wide, unless the
claim sets `max_ci_width`. With 7 actives that is at 0 of 7 and at 7 of 7.
