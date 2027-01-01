# Pooled sd, pooled se and the pooling check

`pooled_sd` is the run-to-run sd over many ligands, or over any other groups. `pooled_se` is that sd turned into the
standard error of a group's mean, and `pool_check` says whether the groups may be pooled at all. All three are
`kind = "value"`. The code is in `claimcheck/relate.py`, the tests are in `tests/test_pooled_sd.py`.

The reason to pool is that the sd of a few runs is a poor one. After 3 runs of one ligand, the true sd can be anything
from 0.52 to 6.3 times the one you measured. Pooled over 8 ligands with 3 runs each, it is 0.745 to 1.52 times (95%
intervals, for normally distributed runs).

## What it computes

Take `n_g` runs in group `g`, with the sample variance `s_g^2`:

    pooled sd = sqrt( sum_g (n_g - 1) s_g^2 / sum_g (n_g - 1) )        degrees of freedom  df = sum_g (n_g - 1)
    pooled se = pooled sd / sqrt( n_eff )                              n_eff = harmonic mean of the n_g (default), or arithmetic

So the pooled sd is the root of the mean variance, where a group counts by its degrees of freedom, its number of runs
minus one. One-way ANOVA calls its square the residual mean square. For duplicates (`n_g = 2`) it is Dahlberg's method
error, `sqrt(sum d^2 / 2n)`, for n pairs that differ by d. A group with one value has no spread, so it is left out and
counted (`n_groups_dropped`, `groups_dropped`).

```toml
[[relationships]]
id = "PD1"
x = "runs.ddg"
y = "runs.ddg"                  # a one-column method: x = y
kind = "value"
method = "pooled_sd"            # or "pooled_se"
group = "ligand"                # the column within which the replicates sit
resampling_unit = "ligand"      # must equal `group`: a group is one independent draw, its rows are not. You may leave
                                # it out, unless the dataset declares another unit
protocol = "timestep_fs"        # optional: a column that must hold one value for the groups to be poolable
interval = "chi2"               # optional: "chi2" or "bootstrap"; the default depends on the number of groups (below)
# replicate_mean = "harmonic"   # pooled_se only, optional: "harmonic" (default) or "arithmetic"
pool_check = "PD1_check"        # optional: the id of a pool_check claim whose verdict is shown beside this one
claimed_range = [0.0, 0.3]
```

## Which interval decides

The result has two 95% intervals, and no p value. `ci_lo` and `ci_hi` repeat the interval that decides the verdict.

- `ci_chi2_lo` and `ci_chi2_hi` are the chi-square interval. It is exact when the runs are normally distributed and
  all groups have the same sd.
- `ci_bootstrap_lo` and `ci_bootstrap_hi` come from 2,000 draws of whole groups. This interval needs neither of the
  two, but it is too narrow when there are few groups, and with 2 groups there is none.

Below 35 groups the first one decides, from 35 on the second. The bootstrap draws groups, so their number is its
sample size. The value 35 is our choice. It carries over what Hesterberg (2015) found for the mean of an exponential
population: the t interval is more accurate than the percentile bootstrap up to n = 34. An `interval` in the claim
overrides the default, and any word other than `chi2` or `bootstrap` makes the claim `unverifiable`. In the result,
`interval` and `interval_source` say which one was used and why.

A third interval, `ci_satterthwaite_lo` and `ci_satterthwaite_hi`, never decides. It is the chi-square interval on
fewer degrees of freedom (`df_satterthwaite`), for groups whose sds differ. Its weights are the sample variances,
which are poor after 2 or 3 runs.

The chi-square interval is the estimate times these two factors:

| df | example | lower | upper |
|---|---|---|---|
| 2 | one ligand, 3 runs | 0.52 | 6.29 |
| 4 | 2 ligands, 3 runs | 0.60 | 2.87 |
| 16 | 8 ligands, 3 runs | 0.745 | 1.522 |
| 40 | 20 ligands, 3 runs | 0.82 | 1.28 |

How often each interval holds the true value was measured on simulated groups with a true sd of 1.7
(`test_interval_coverage_with_normal_and_heavy_tailed_replicates_is_recorded` prints it with `pytest -s`). A 95%
interval should do so in 0.95 of the cases. "t, 5 df" is Student's t on 5 degrees of freedom, where now and then a run
lies far out (heavy tails). The standard error is about 0.02 at 300 draws and 0.03 at 150.

| design | replicates | exact chi-square | bootstrap |
|---|---|---|---|
| 8 groups of 3 runs (draws 300) | normal | 0.953 | 0.857 |
| 40 groups of 3 runs (draws 150) | normal | 0.967 | 0.953 |
| 8 groups of 3 runs (draws 300) | t, 5 df | 0.867 | 0.760 |
| 40 groups of 3 runs (draws 150) | t, 5 df | 0.860 | 0.900 |

- With 8 groups the bootstrap interval is too narrow, whatever the noise (0.76 to 0.86).
- The chi-square interval is right for normal runs (0.952 over 16,000 simulated sets of 8 groups of 3) and too narrow
  for heavy tails, with 8 groups as with 40 (0.86 to 0.87).
- With 40 groups the bootstrap is the better one for heavy tails (0.90 against 0.86) and a little the worse for normal
  runs (0.95 against 0.97). These differences are about one standard error, so they support the default but not the
  exact value 35.

## Effective number of replicates for pooled_se

`pooled_se` divides the pooled sd by the root of the number of runs per group. When that number differs between the
groups, `replicate_mean` decides which one to take:

- `"harmonic"`, the default, is `k / sum(1/n_g)` for k groups. The mean of a group has the variance `sigma^2 / n_g`,
  and this is the n that gives back the average of these variances, with every group counted once. Laurencelle (2017)
  uses the same n for unbalanced designs in which all groups count equally.
- `"arithmetic"` is the plain mean of the `n_g`. It is never smaller, so its se is never larger.

The result has `replicate_mean`, `effective_replicates`, `mean_replicates` and `harmonic_replicates`. Howell uses the
harmonic mean only when the group sizes are nearly equal, and not when the variances differ. The
`n_0 = (N - sum n_g^2 / N) / (a - 1)` of an unbalanced ANOVA (N values in a groups) belongs to the variance between
groups and not to the error of a mean, so it is not used.

## Failed runs and missing labels

A value that is NaN, infinite, blank or not a number makes the claim `unverifiable`, and the reason names the groups
with the counts (`L00 (1), L02 (2)`). It stands for a failed run, such as a simulation whose coordinates became NaN,
or a free energy from non-finite work. Averaging it would invent a number, and dropping it would shrink its group
without telling you. So record the failure with its reason and leave the run out of the table yourself. `n_nonfinite`
and `n_not_a_number` count such values.

A value without a group label makes the claim `unverifiable` too, because nothing says which group it belongs to.

## What pooling assumes

1. One sd for every group. If the groups have different sds, the pooled value is a root mean square of them and
   describes no group. Bland asks for the same: the error is the same for all and does not depend on the size of the
   value, and that is to be checked first.
2. One way of measuring for every group. Repeatability is the spread of results from one method, laboratory, operator
   and instrument within a short time (ISO 5725-2), and NIST combines gauges only when they are at the same level of
   precision (2.4.4.1). For free energies this means one potential, one time step, one integrator and one protocol.
3. Independent runs: different seeds, and better also different starting coordinates (Mey et al. 2020, Sec. 4.2).
4. For the chi-square interval only: normally distributed runs.

## When to pool, and when not

Pool when you have many groups with a few runs each, and nothing says that their noise differs. NIST pools the sds of
a gauge for the same reason (2.4.4.1). Do not pool when

- the groups were measured with different protocols,
- the sd grows with the mean of the group or with the size of the system. Bland asks for this plot first, and the
  result has `group_mean` and `group_sd` for it,
- a few groups are far noisier than the rest,
- the spread of one group is itself the question, such as how well one ligand repeats.

If the time step, the potential, the force field, the charges or any other setting differs between groups, put it in a
column and name that column with `protocol = "<column>"`. Then read `pool_justified`, or make a `pool_check` claim. If
it fails, pool within each setting: one claim per setting, each on a table with the groups of that setting only, as in
case (c) below. No statistic finds a mixture of settings when the sds happen to be alike, so this column is the only
protection.

The runs of one group can also differ by more than the error within a run explains. Grossfield et al. call that dark
uncertainty (Sec. 7.7). It is a finding of its own, and pooling hides it.

## The three criteria and `pool_check`

Every pooled result says whether its groups look poolable. `pool_criteria` has three criteria, each `pass`, `fail` or
`not_computed`, with its value, its threshold and its source (`pooling_trigger` in `relate.py`, "the trigger rule" in
the text of the verdict):

| criterion | passes when | where it comes from |
|---|---|---|
| `fmax` | the largest group variance divided by the smallest is at most Hartley's F-max bound at 5%, each group on its own degrees of freedom. A smallest sd of 0 fails | Hartley 1950, the statistic and the 5%. The bound is computed from its definition (`fmax_critical`). It gives `F(0.975; df, df)` for 2 groups, and 8.363 for 3 groups with 6 degrees of freedom each, where a published table has 8.4 |
| `bf` | the p of the Brown-Forsythe test is above 0.10. It needs 3 groups with 3 or more values, and deviations from the median that differ within a group by more than rounding | Brown and Forsythe 1974, in the form with the median, which NIST 1.3.5.10 recommends. The 0.10 is our choice |
| `protocol` | the `protocol` column has one value in all groups used. Not computed without that column | our choice, for the reason given above |

`pool_justified` is true when none of them failed, `pool_failed` names those that did, and `pool_unchecked` those that
could not be computed. This is reported and nothing more: the interval alone decides a `pooled_sd` or `pooled_se`
claim.

Each criterion guards against something else:

- `fmax` against a few groups that are far noisier than the rest. It looks at the two extreme sds, which scatter
  widely by chance after 2 or 3 runs, so its bound is wide.
- `bf` against a spread that differs across many groups, which the two extremes can miss. It compares how far the
  values lie from the median of their group and does not need normal runs. But with 3 runs per group one of the 3
  deviations is always 0, and it has almost no power: it seldom finds a difference that is there. (Hines and Hines
  propose to take these zeros out, which is not implemented.) A pass at 0.05 would then be read as "the sds are
  equal", so the threshold is 0.10. Groups of 2 are left out, because their two deviations are equal whatever the
  values are.
- `protocol` against runs made with different settings, whose spreads are different quantities. It is what you declare
  and not a test.

`method = "pool_check"` with `claimed = 1` turns "these groups may be pooled" into a claim. It takes the same `x = y`,
`group`, `resampling_unit` and `protocol`. Nothing is drawn at random, so it has no interval.

| verdict | when | estimate |
|---|---|---|
| `refuted` | a criterion failed. The reason names it with its number and threshold | 0 |
| `agrees` | none failed, and `fmax` or `bf` passed with 3 or more values in every pooled group. (A group of one value is not pooled, and the reason counts it) | 1 |
| `unverifiable` | none failed, but `fmax` and `bf` could not confirm anything, mostly because a group has only 2 runs. Or nothing could be computed | 1, or none |

With 2 runs in a group, `fmax` can refute but not confirm. Its bound is then so wide that a pass says nothing: for 8
groups of 2 runs, one sd may be 215 times another. But groups with one common sd exceed it only 1 time in 20, at any
number of runs, so a failure counts. Asking for 2 degrees of freedom is our choice. `bf` does not see the groups of 2,
so there too a failure refutes and a pass confirms nothing.

Any other `claimed`, and any `claimed_range`, makes the claim `unverifiable`. "Pooling is not justified" is not a
claim you can make.

To show the check beside the estimate, write `pool_check = "<claim id>"` in the `pooled_sd` or `pooled_se` claim. Its
text then ends with the verdict and the reason of that check, and the result has `pool_check`, `pool_check_verdict`
and `pool_check_same_data`. The verdict of the claim itself does not change. If there is no such claim, or it is not a
`pool_check`, the text says so. The check should read the same column and group as the estimate. If it does not,
`pool_check_same_data` is false and the text says that too. For a check with a mistake in it, it is null. Give the
check the `protocol` column as well, otherwise it does not look at it.

## A worked example

Six ligands with three runs each, made-up values in kcal/mol: L1 10.2, 10.9, 10.5; L2 -3.1, -2.6, -2.9; L3 4.0, 4.8,
4.3; L4 7.7, 7.9, 8.4; L5 1.2, 0.6, 1.0; L6 -6.0, -5.5, -6.2. The claim: the run-to-run sd is within [0, 1] kcal/mol.

    group sds        0.351, 0.252, 0.404, 0.361, 0.306, 0.361      (ratio of largest to smallest 1.61)
    pooled sd        0.342 kcal/mol on 12 df
    chi-square CI    [0.246, 0.565]  (decides: 6 groups is below 35)
    bootstrap CI     [0.306, 0.376]
    Brown-Forsythe   p = 0.995 (3 replicates per group: almost no power)
    F-max            variance ratio 2.58 against a bound of 266 (k = 6, df = 2)
    pool_justified   true; protocol not computed (no column declared)
    verdict          agrees: the chi-square interval lies inside [0, 1]

With a claimed range of [0, 0.5] the choice of the interval would decide. The chi-square interval reaches beyond 0.5,
so the claim is `unverifiable`. With `interval = "bootstrap"` it would agree.

## Three made-up cases

None of these numbers is a measurement. The runs are drawn from normal distributions with fixed seeds in
`tests/test_pooled_sd.py`, which checks most of the numbers below. The sds are in kcal/mol.

(a) 8 ligands, 3 runs each, true sds 0.10 to 0.30, one time step (2 fs). All three criteria are computed and pass.

    pooled sd        0.145 on 16 df;  chi-square [0.108, 0.221] (decides);  bootstrap [0.082, 0.201]
    group sds        0.043 to 0.260 (ratio 6.0, although the true sds differ threefold: 3 runs scatter widely)
    fmax             variance ratio 36.4 against a bound of 403.1       pass
    bf               p = 0.698                                           pass
    protocol         one value (2)                                       pass
    pool_justified   true;  pool_check: agrees (confirmed by fmax, bf)

(b) 8 ligands, 2 runs each, the same sds, one time step. Brown-Forsythe cannot be computed.

    pooled sd        0.126 on 8 df;  chi-square [0.085, 0.242] (decides);  bootstrap [0.081, 0.167]
    fmax             variance ratio 54.2 against a bound of 46,271 (1 df)   pass, cannot confirm
    bf               not computed
    protocol         one value (2)                                       pass
    pool_justified   true as built (nothing computed failed), pool_unchecked = ["bf"];  pool_check: unverifiable

Here only the protocol says anything, and that is what you declared yourself. Read "justified" as "nothing found
against pooling" and not as "the sds are equal". Look at `group_sd` against `group_mean`, make sure in another way
that the settings are the same, and add a third run to every ligand. While one ligand has 2 runs, the claim can be
refuted, by a mixed protocol or an sd ratio above the bound, but not confirmed.

(c) 4 ligands at 4 fs and 4 at 2 fs, 3 runs each (true sds 0.10 to 0.20 at 2 fs, 0.40 to 0.60 at 4 fs), all pooled
together:

    pooled sd        0.465 on 16 df;  chi-square [0.346, 0.707]
    fmax             variance ratio 303 against a bound of 403           pass
    bf               p = 0.605                                           pass
    protocol         two values (2, 4)                                   FAIL
    pool_justified   false, pool_failed = ["protocol"];  pool_check: refuted

Both numerical criteria pass, and the 0.465 describes neither setting. Pooled within each time step, with one claim
per setting on a table with its own ligands, both are justified:

    2 fs    pooled sd 0.110 on 8 df, chi-square [0.074, 0.211]
    4 fs    pooled sd 0.648 on 8 df, chi-square [0.438, 1.241]

## References

Read for this page, whole or in the part named:

- Hesterberg T. What teachers should know about the bootstrap: resampling in the undergraduate statistics curriculum.
  Am Stat 69(4):371-386, 2015. doi 10.1080/00031305.2015.1089789; arXiv 1411.5279. The percentile interval of a mean
  is too narrow by about `sqrt((n-1)/n)`. With two samples or strata, the size of each one counts.
- NIST/SEMATECH e-Handbook of Statistical Methods.
  [1.3.5.8](https://www.itl.nist.gov/div898/handbook/eda/section3/eda358.htm): the chi-square interval of an sd,
  without a warning that it needs normal data.
  [1.3.5.10](https://www.itl.nist.gov/div898/handbook/eda/section3/eda35a.htm): the Levene test, best with the median,
  less sensitive to data that are not normal than Bartlett's.
  [2.4.4.1](https://itl.nist.gov/div898/handbook/mpc/section4/mpc441.htm): the repeatability sd pooled over days, runs
  and check standards, on `LK(J-1)` degrees of freedom.
  [2.4.4.4.4](https://itl.nist.gov/div898/handbook/mpc/section4/mpc444.htm): pooled over 5 wafers, on 300.
- SAS/STAT, details of the VARCOMP procedure.
  https://go.documentation.sas.com/api/docsets/statug/v_023/content/statug_varcomp_details11.htm. The interval of
  Graybill and Wang for a weighted sum of variances, which is what a pooled variance over unequal groups is. It is
  made from F percentiles and is not implemented here.
- Laurencelle L. The unweighted "harmonic mean" solution for unbalanced anova designs: a detailed argument. The
  Quantitative Methods for Psychology 13(1):95-104, 2017. doi 10.20982/tqmp.13.1.p095. In French; we read the abstract
  and the formula of the harmonic mean.
- Howell DC. Unequal sample sizes and multiple comparisons. University of Vermont.
  https://www.uvm.edu/~statdhtx/StatPages/MultipleComparisons/unequal_ns_and_mult_comp.html
- Bland JM. How do I analyse observer variation studies? University of York.
  https://www-users.york.ac.uk/~mb55/meas/observer.pdf. The within-subject sd is the root of the residual mean square
  of a one-way ANOVA with the subjects as groups. It does not treat groups of unequal size.
- Mey ASJS, Allen BK, Bruce Macdonald HE, Chodera JD, et al. Best practices for alchemical free energy calculations
  [Article v1.0]. Living J Comput Mol Sci 2(1):18378, 2020 (arXiv 2008.03067v3). Sec. 4.2: two or three runs with one
  protocol, whose sd is a crude estimate; stricter with other input coordinates for each. Sec. 8.4: a large variance
  between random seeds points to a problem with convergence. The checklist asks for more than 3 runs, which is not
  what the text says.
- Grossfield A, Patrone PN, Roe DR, Schultz AJ, Siderius DW, Zuckerman DM. Best practices for quantification of
  uncertainty and sampling quality in molecular simulations [Article v1.0]. Living J Comput Mol Sci 1(1):5067, 2019.
  doi 10.33011/livecoms.1.1.5067. Footnote 11: an sd from an experiment is itself a random quantity. Sec. 7.5: for few
  samples the factor of a 95% interval comes from Student's t. Sec. 7.7: dark uncertainty. Its "pooling analysis"
  (Sec. 7.4) is about linear approximations and not about pooled variances. Neither of the two guides gives an
  interval for the spread of repeats.
- Bhati AP, Wan S, Hu Y, Sherborne B, Coveney PV. Uncertainty quantification in alchemical free energy methods. J Chem
  Theory Comput 14(6):2867-2880, 2018. doi 10.1021/acs.jctc.7b01143. We read the first 70%: at least 5 replicas for
  TIES and 25 for ESMACS, ranges of 0.8 to 1.3 kcal/mol per system, no pooling over ligands and no test of equal
  variances.
- Baumann HM, Horton JT, Henry MM, et al. Large-scale collaborative assessment of binding free energy calculations for
  drug discovery using OpenFE. J Chem Inf Model 66(11):6429-6452, 2026. doi 10.1021/acs.jcim.6c00089. We read the
  first 40%: three runs per edge, whose sd is the uncertainty of the edge, and no pooling over edges. The repeats lie
  within 1 kcal/mol for 83.5% of the public and 71.7% of the private edges, so the spread differs between edges. Three
  repeats are probably too few to relate its two estimates of the error.

One search for a paper that pools the spread of repeats over ligands in relative binding free energies found none.

Named for what they introduced or treat. We looked at the records or abstracts and did not read the text:

- Graybill FA, Wang CM. Confidence intervals on nonnegative linear combinations of variances. J Am Stat Assoc
  75(372):869-873, 1980. doi 10.1080/01621459.1980.10477565
- Hahn GJ, Meeker WQ. Statistical Intervals: A Guide for Practitioners. Wiley, 1991. doi 10.1002/9780470316771. Sec.
  4.3 has the chi-square interval.
- Efron B, Tibshirani RJ. An Introduction to the Bootstrap. Chapman and Hall, 1993. doi 10.1007/978-1-4899-4541-9
- Satterthwaite FE. An approximate distribution of estimates of variance components. Biometrics Bulletin
  2(6):110, 1946. doi 10.2307/3002019. The effective degrees of freedom.
- Searle SR, Casella G, McCulloch CE. Variance Components. Wiley, 1992 (2006 reprint).
- Lessells CM, Boag PT. Unrepeatable repeatabilities: a common mistake. Auk 104(1):116-121, 1987.
- Brown MB, Forsythe AB. Robust tests for the equality of variances. J Am Stat Assoc 69(346):364-367, 1974. doi
  10.1080/01621459.1974.10482955
- Levene H. Robust tests for equality of variances. In: Olkin I, et al., eds. Contributions to Probability and
  Statistics: Essays in Honor of Harold Hotelling. Stanford University Press; 1960:278-292.
- Bartlett MS. Properties of sufficiency and statistical tests. Proc R Soc Lond A 160:268-282, 1937. doi
  10.1098/rspa.1937.0109
- Hartley HO. The maximum F-ratio as a short-cut test for heterogeneity of variance. Biometrika 37(3-4):308-312, 1950.
  doi 10.1093/biomet/37.3-4.308
- Cochran WG. The distribution of the largest of a set of estimated variances as a fraction of their total. Ann Eugen
  11:47-52, 1941. doi 10.1111/j.1469-1809.1941.tb02271.x. The screen for outlying laboratories in ISO 5725-2 (Sec.
  8.3.4). Not implemented.
- Hines WGS, Hines RJO. Increased power with modified forms of the Levene (Med) test for heterogeneity of variance.
  Biometrics 56(2):451-454, 2000. doi 10.1111/j.0006-341x.2000.00451.x
- Bland JM, Altman DG. Three statistics notes in the BMJ, 1996: Measurement error, 312:1654 (doi
  10.1136/bmj.312.7047.1654); Measurement error and correlation coefficients, 313:41-42 (doi 10.1136/bmj.313.7048.41);
  Measurement error proportional to the mean, 313:106.
- ISO 5725-2:2019, Accuracy (trueness and precision) of measurement methods and results, Part 2.
- Dahlberg G. Statistical Methods for Medical and Biological Students. Allen and Unwin, 1940. We know it from a paper
  on the error of the method (PMC4296599). The identity for duplicates above is algebra and is tested.
- Wan S, Bhati AP, Zasada SJ, Coveney PV. Rapid, accurate, precise and reproducible ligand-protein binding free energy
  prediction. Interface Focus, 2020. doi 10.1098/rsfs.2020.0007
- Wang L, Wu Y, Deng Y, et al. Accurate and reliable prediction of relative ligand binding potency in prospective drug
  discovery by way of a modern free-energy calculation protocol and force field. J Am Chem Soc 137(7):2695-2703, 2015.
  A text search finds cycle closure and sampling errors, and no sd of repeats.
- A ChemRxiv preprint with sds over 30 replicas of 4 ns FEP+ runs per ligand pair (chemrxiv 61bb2c3502c21441b427b404).
