# Paired difference of correlations (`kind = "correlation_difference"`)

Added 2026-11-02 in the development copy `/home/ben/code/claimcheck_paired_diff` of the lab claimcheck. Not applied to `/home/ben/code/claimcheck`.

**Question it answers.** Does a score `x` track a label better than a reference score `y` does? The estimate is
`rho(x, against) - rho(y, against)`, one number per claim, with an interval and a verdict. Used for "adding the hydration term does not raise
per-target rho" (`x` = score with the term, `y` = score without it, `against` = the measured label).

## Schema (the one already registered in `context.pending.toml` of `miel_relax_mopac` and `miel_mopac_10a`, unchanged)

    [[relationships]]
    id = "PH_p38_hydration_unrelaxed"
    x = "p38.s_none_hyd_6"         # treatment score
    y = "p38.s_none_none_6"        # reference score
    against = "p38.label"          # the label both are correlated with, required
    kind = "correlation_difference"
    method = "spearman_paired_difference"   # or pearson_paired_difference, kendall_paired_difference
    claimed_range = [-inf, 0.0]    # or `claimed = v`, judged by the same rules as value claims
    resampling_unit = "ligand"

x, y and against must be columns of one dataset, each with a declared unit. The resampling unit must be a column.

## Method

- Rows are used only if x, y and against are all finite, so both correlations see the same rows. `dropped` counts the rest.
- The interval is the 95% percentile bootstrap over the resampling unit, with both correlations recomputed on every resample
  (`bootstrap_rows`, same seed and draw order as `bootstrap_ci`; `bootstrap_ci` itself is untouched).
- `p_value` is a two-sided bootstrap p (twice the smaller tail, with +1), labelled as one in `p_method`. It is not a permutation p: swapping x and y per row
  is not a valid null when the two scores are on different scales.
- `r_squared` is null (a difference is not a relationship); the two correlations are on the row as `rho_x` and `rho_ref`.
- The row also carries `n_rows`, `dropped`, `n_units`, `seed`, `n_boot`, `against` and `difference_of`.
- Verdicts: the same rules as value claims (`_value_verdict`): a `claimed_range` agrees when the whole interval lies inside it, is refuted when it lies outside, and is
  unverifiable when it straddles a bound; a point `claimed` is judged by the interval.
- `unverifiable` (never a number): `against` missing, a column or unit absent or undeclared, columns from different datasets, a constant column or fewer than 3 usable
  rows, fewer than 3 units, a method that does not match the kind.

## What is not in it

- The sign test across targets is not part of this estimator. `sign_test` already counts one value per unit; the per-target deltas are written by the analysis rule
  and the sign test reads them. The pending `S2_SIGN_6` and `S10_SIGN_10` claims have no `claimed` value yet and their `x` is free text, so they need an owner decision and a
  dataset with one row per target before they can move.
- `tie_tol` is not accepted for these methods.

## Evidence (all run 2026-11-02 with the development copy)

- `tests/test_correlation_difference.py`: 14 tests, written before the implementation (known orientation, x = y gives exactly 0 with interval [0, 0], a monotone transform
  gives 0 for Spearman and not for Pearson, a real gain and a real loss, joint row drop, the three correlations, seed and p, units resampled not rows, degenerate inputs).
- Whole claimcheck suite: 471 passed and 3 failed with the change; 457 passed and the same 3 failed on a pristine copy
  (`test_dependencies::test_every_third_party_import_is_declared`, `test_grading::test_a_suspect_line_is_reported_and_does_not_fail_the_check`,
  `test_vanished::test_no_store_is_not_a_clean_bill_of_health`: failures already present before this change).
- Control: over the 426 existing claims of `miel_relax_mopac`, no verdict, estimate or interval moved.
- Real data: the 60 pending paired-difference claims of `miel_relax_mopac` adjudicate (stage 1: 2 agree on p38, 1 refuted on thrombin after relaxation, 5 unverifiable; stage 2: 7
  agree, 45 unverifiable). Point estimates equal the stored `paired_diff.csv` deltas to the printed precision; intervals differ slightly because the bootstrap draws differ.

## Applying it

`relate_paired_difference.patch` (in this directory) is the diff of `claimcheck/relate.py` against the lab copy plus the new test. Applying it changes `relate_sha256`, so every existing
`results/claims.json` then grades stale until `check_claims` is rerun, and the vendored snapshots in the three data repositories no longer match the checker. That is the
owner's decision, as is committing claimcheck (its working tree is uncommitted).
