# BM_STDLIB_P1_core_modules_run_without_third_party_imports

PREDICTION: all 14 core Claimcheck modules import and execute behind a meta-path import hook blocking every third-party package (14 of 14 gives exact Clopper-Pearson [0.768, 1.0]).

binomial_count = 1, 95% CI [0.7684, 1] over 14 case_id(s); claimed range [0.6, 1]: AGREES. the exact 95% Clopper-Pearson CI [0.7684, 1] for the share = 1 (14 of 14 case_id(s) pass, 0 dropped as missing; exact two-sided binomial p = 0.000122 against 0.5), 14 independent case_id(s), nothing resampled lies within the claimed range [0.6, 1]

System claimcheck_benchmark; 14 rows, level test_case; data stdlib_audit: data/stdlib_core_audit.csv

The canvas: x axis stdlib_audit.stdlib_ok (1), y axis stdlib_audit.stdlib_ok (1). 14 points from data/stdlib_core_audit.csv; one point is one row. 14 case_id(s), one colour per case_id, each named in the key (matplotlib tab20). The value is spread over the case_id on the x axis, which is the axis the interval is taken over, not a second measured quantity. The horizontal lines, each at 0.6 pt, are claimed lower bound at 0.6; claimed upper bound at 1; estimate at 1. No error bars are drawn: the interval in the result line above belongs to the claim, not to a point.
