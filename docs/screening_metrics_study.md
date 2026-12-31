# Simulations behind the screening methods

The pages of `roc_auc`, `bedroc` and `topn_recovery` quote these simulations. They are about statistics, not about
claimcheck, and take several minutes, so they are not in `tests/`:

    python -m pytest -rP docs/studies/test_screening_metrics_study.py

Run this in the root of the repository, with numpy, scipy and RDKit installed. Each of the 15 tests checks its finding
and prints its table. The tables below are from one run, with fixed seeds. N is the number of compounds, n
the number of actives, Ra = n / N, and position 1 is the best score. A screen is one simulated ranking of one library,
and an sd is the standard deviation from screen to screen.

## 1. What alpha = 20 weights

The first fraction z of the list carries (1 - exp(-alpha z)) / (1 - exp(-alpha)) of the weight of a BEDROC. At alpha =
20 and z = 0.08 that is 0.798103. Exactly 80% is reached at 8.047% of the list. In whole positions, the first 80 of
1,000 carry 0.798103 and the first 28 of 357 (7.84% of the list) carry 0.791669.

## 2. BEDROC does not saturate

A perfect ranking gives exactly 1 and the worst exactly 0 at every share of actives tested, by the closed form of the
paper, by the min-max form and by RDKit's `CalcBEDROC`. What changes is the highest value of RIE and what a random
ranking scores.

| n of N | alpha * Ra | BEDROC, perfect | BEDROC, worst | RIE ceiling | BEDROC of a random ranking |
|---|---|---|---|---|---|
| 7 of 357 | 0.392 | 1.000000 | 0.000000 | 16.544 | 0.0604 |
| 10 of 1,000 | 0.200 | 1.000000 | 0.000000 | 18.127 | 0.0552 |
| 36 of 357 | 2.017 | 1.000000 | 0.000000 | 8.597 | 0.1163 |
| 100 of 357 | 5.602 | 1.000000 | 0.000000 | 3.557 | 0.2811 |
| 178 of 357 | 9.972 | 1.000000 | 0.000000 | 2.006 | 0.4986 |
| 300 of 357 | 16.807 | 1.000000 | 0.000000 | 1.190 | 0.8335 |

At 7 of 357 the best ranking that is not perfect (positions 1 to 6 and 8) scores 0.99346.

## 3. The sd of BEDROC and the 1/sqrt(8n) planning figure

Truchon and Bayly (doi 10.1021/ci600426e) give 1/sqrt(8n), for n actives, as the largest sd of BEDROC. It is a fit to
simulations with N = 25,000 in which the positions of the actives follow an exponential distribution with parameter
lambda. Their largest values, 0.11, 0.05, 0.035 and 0.025 at n = 10, 50, 100 and 200, match it (read on the
publisher's web page, not in the PDF). At n = 7 it is 0.1336.

The same model with 7 actives among 357, 20,000 screens per lambda:

| lambda | mean BEDROC | sd BEDROC | mean AUC | sd AUC |
|---|---|---|---|---|
| 0.001 | 0.0616 | 0.0685 | 0.5019 | 0.1104 |
| 2 | 0.1260 | 0.0939 | 0.6576 | 0.1006 |
| 5 | 0.2391 | 0.1173 | 0.8100 | 0.0697 |
| 10 | 0.3945 | 0.1269 | 0.9058 | 0.0377 |
| 12.4 | 0.4502 | 0.1271 | 0.9251 | 0.0307 |
| 15 | 0.5038 | 0.1248 | 0.9397 | 0.0251 |
| 20 | 0.5851 | 0.1198 | 0.9567 | 0.0188 |
| 30 | 0.6981 | 0.1051 | 0.9734 | 0.0123 |
| 40 | 0.7704 | 0.0924 | 0.9817 | 0.0091 |
| 60 | 0.8598 | 0.0705 | 0.9899 | 0.0058 |
| 100 | 0.9383 | 0.0428 | 0.9959 | 0.0031 |

The largest sd is 0.1271, below 0.1336, at lambda about 12. (The paper has it where alpha and lambda are about equal.)
The formula is not a limit. A score that puts each active at the very top or the very bottom, with probability one
half each, has an sd of 0.1894 at n = 7. That is the limit for a mean of n independent terms between 0 and 1,
1/sqrt(4n) = 0.1890.

## 4. Bootstrap interval widths of AUC and BEDROC at 7 actives

7 actives among 357, 120 screens per row, and 300 bootstrap draws of the compounds for each (draws without any active
do not count). The widths are medians of the 95% interval. Two models: normal scores (decoys N(0, 1), actives
N(d, 1)), and positions of the actives drawn with probability proportional to exp(-lambda k / N). Chance is 0.5 for
AUC and 0.0604 for BEDROC, so the two widths are on different scales.

| model | mean AUC | mean BEDROC | sd AUC | sd BEDROC | width AUC | width BEDROC | share of screens with BEDROC wider |
|---|---|---|---|---|---|---|---|
| binormal d = 0 | 0.516 | 0.064 | 0.118 | 0.067 | 0.430 | 0.126 | 0.10 |
| binormal d = 0.5 | 0.640 | 0.149 | 0.103 | 0.117 | 0.417 | 0.339 | 0.38 |
| binormal d = 0.954 | 0.760 | 0.262 | 0.095 | 0.133 | 0.324 | 0.519 | 0.77 |
| binormal d = 1.5 | 0.846 | 0.401 | 0.069 | 0.143 | 0.245 | 0.581 | 0.96 |
| binormal d = 1.812 | 0.901 | 0.530 | 0.056 | 0.156 | 0.177 | 0.591 | 0.99 |
| binormal d = 2.5 | 0.962 | 0.758 | 0.036 | 0.126 | 0.060 | 0.466 | 1.00 |
| binormal d = 3.5 | 0.994 | 0.938 | 0.009 | 0.057 | 0.010 | 0.155 | 1.00 |
| exponential lambda = 0.001 | 0.502 | 0.065 | 0.112 | 0.068 | 0.450 | 0.112 | 0.11 |
| exponential lambda = 5 | 0.812 | 0.217 | 0.064 | 0.109 | 0.227 | 0.431 | 0.76 |
| exponential lambda = 10 | 0.908 | 0.405 | 0.035 | 0.119 | 0.123 | 0.525 | 1.00 |
| exponential lambda = 20 | 0.957 | 0.568 | 0.016 | 0.108 | 0.062 | 0.478 | 1.00 |
| exponential lambda = 40 | 0.981 | 0.764 | 0.010 | 0.096 | 0.033 | 0.399 | 1.00 |
| exponential lambda = 100 | 0.996 | 0.935 | 0.004 | 0.050 | 0.012 | 0.180 | 1.00 |

For a score that works (mean AUC 0.76 and above, every row) BEDROC has the wider interval. Near chance AUC has it,
three to four times wider. The order changes between a mean AUC of 0.64 and 0.76. The width of 0.010 at a mean AUC of
0.994 is not precision: with 7 actives, the resamples pile up at the upper end.

## 5. Clopper-Pearson when the actives compete for the shortlist

`topn_recovery` gives the Clopper-Pearson interval for k of K actives in the first N of M. Written down before the
run: it should hold the expected share of the actives that a score puts in the first N, for actives drawn like these
(normal scores, shifted by d) and new decoys in every screen, and a coverage below 0.93 in any design would rule it
out. Coverage is the share of the 20,000 screens per row whose interval holds the true value.

| K | M | N | d | expected share | coverage of the 95% interval | var(k) / binomial variance |
|---|---|---|---|---|---|---|
| 7 | 357 | 50 | 0 | 0.1389 | 0.9922 | 0.971 |
| 7 | 357 | 50 | 0.5 | 0.2753 | 0.9829 | 0.969 |
| 7 | 357 | 50 | 0.954 | 0.4404 | 0.9808 | 0.962 |
| 7 | 357 | 50 | 1.5 | 0.6469 | 0.9919 | 0.965 |
| 7 | 357 | 50 | 2.5 | 0.9109 | 0.9815 | 0.981 |
| 7 | 357 | 18 | 0 | 0.0505 | 0.9967 | 0.984 |
| 7 | 357 | 18 | 0.5 | 0.1248 | 0.9951 | 0.963 |
| 7 | 357 | 18 | 0.954 | 0.2346 | 0.9930 | 0.940 |
| 7 | 357 | 18 | 1.5 | 0.4143 | 0.9637 | 0.904 |
| 7 | 357 | 18 | 2.5 | 0.7603 | 0.9916 | 0.928 |
| 30 | 1,500 | 75 | 0 | 0.0499 | 0.9860 | 0.984 |
| 30 | 1,500 | 75 | 0.5 | 0.1225 | 0.9590 | 0.951 |
| 30 | 1,500 | 75 | 0.954 | 0.2337 | 0.9760 | 0.930 |
| 30 | 1,500 | 75 | 1.5 | 0.4129 | 0.9822 | 0.912 |
| 30 | 1,500 | 75 | 2.5 | 0.7568 | 0.9786 | 0.913 |
| 40 | 200 | 50 | 0 | 0.2497 | 0.9846 | 0.812 |
| 40 | 200 | 50 | 0.5 | 0.3874 | 0.9852 | 0.749 |
| 40 | 200 | 50 | 0.954 | 0.5194 | 0.9842 | 0.721 |
| 40 | 200 | 50 | 1.5 | 0.6708 | 0.9831 | 0.714 |
| 40 | 200 | 50 | 2.5 | 0.8805 | 0.9904 | 0.764 |
| 20 | 100 | 10 | 0 | 0.1005 | 0.9967 | 0.793 |
| 20 | 100 | 10 | 0.5 | 0.1808 | 0.9899 | 0.684 |
| 20 | 100 | 10 | 0.954 | 0.2678 | 0.9953 | 0.557 |
| 20 | 100 | 10 | 1.5 | 0.3669 | 0.9998 | 0.369 |
| 20 | 100 | 10 | 2.5 | 0.4772 | 1.0000 | 0.086 |

The coverage is 0.959 to 1.000, never below 0.95, and the count varies less than a binomial one in every design, so
the interval is on the safe side. [The page of the method](topn_recovery.md#why-not-binomial_count) compares the
binomial tail with the exact one for 7 actives and the first 50 of 357.

## 6. Exact ties in the permutation p

A permuted value exactly as far from chance as yours counts for the p, and in floating point such a tie can get lost.
To see how often, every order of y on 7 rows was taken as the observed one against every other and decided in exact
fractions. The table counts how often `abs(r - centre) >= abs(obs - centre)` is wrong, and how often
`relate.as_extreme`, the same with 1e-12 allowed.

| design | comparisons | plain float wrong | `as_extreme` wrong |
|---|---|---|---|
| pearson, integer data | 16,129 | 82 | 0 |
| pearson, one-decimal data | 1,106,704 | 1,259 | 0 |
| spearman, untied | 3,249 | 0 | 0 |
| spearman, tied | 6,400 | 0 | 0 |
| spearman, tied, 3 levels | 1,024 | 0 | 0 |
| roc_auc, 3 against 4 | 169 | 3 | 0 |
| roc_auc, 3 against 4, tied | 100 | 1 | 0 |

`roc_auc` (centre 0.5) and `pearson` (centre 0) lose ties without the tolerance. `spearman` was exact here, and so was
`kendall`, whose numerator is an integer (`tests/test_permutation_p.py`). On continuous data two permutations almost
never give the same |r|, so for `pearson` it happens with whole or rounded numbers. Its two rows are from Python 3.13.
On 3.11, where `sum` rounds more, they are 884 of 80,089 and 1,206 of 1,083,681. Every lost tie makes p too small.

How much too small, for `roc_auc` and from the same permutations: with 3 actives against 3 decoys and an AUC of 1/9
the exact two-sided p is 0.2000, the plain comparison gave 0.1514 and `as_extreme` 0.2019 (20,000 draws). With 7
actives among 357 and 300 permutations, a score and its negative, whose exact p is the same, differed in 5 of 40
screens without any signal, by at most 0.00664 (two draws), and in 0 of 40 with `as_extreme`.

## 7. The donor rule of the permutation null

For the p, every unit gets the y values of another unit, the donor: each of its rows is filled with a value drawn from
the donor, and a value can be drawn twice. With units of equal size one could shuffle the donor's values instead, and
with one row per unit the two are the same. For units of several rows the table gives the share of p at or below 0.05
without any effect, which should be 0.05 (Spearman, sd 1 between units in both columns, plus noise per row, 600
datasets per design, 200 permutations each):

| units x rows | row noise sd | as coded | within-block permutation | mean absolute difference in p |
|---|---|---|---|---|
| 15 x 4 | 0.5 | 0.055 | 0.055 | 0.031 |
| 8 x 6 | 0.5 | 0.047 | 0.055 | 0.031 |
| 15 x 4 | 0.05 | 0.045 | 0.043 | 0.030 |
| 30 x 2 | 0.5 | 0.037 | 0.045 | 0.020 |

The standard error of each share is 0.009. Neither rule can be told from 0.05 or from the other, and their p values
differ by about as much as 200 permutations scatter. Another rule would change every p for no measured gain.

## 8. The percentile indices of the bootstrap interval

claimcheck reads its sorted B draws at index int(0.025 B) and int(0.975 B): 50 and 1950 of 2,000, so 50 draws lie
below the lower bound and 49 above the upper one. Linear interpolation, the default of numpy, would read positions
49.975 and 1949.025, less than one draw lower in both cases. Another convention would move every interval by up to one
draw and make none more accurate.
