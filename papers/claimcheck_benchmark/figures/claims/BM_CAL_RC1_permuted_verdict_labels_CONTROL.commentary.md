# BM_CAL_RC1_permuted_verdict_labels_CONTROL

RANDOM CONTROL: a seeded random permutation of three-valued verdicts matches ground truth only at the ~1/3 chance rate.

binomial_count = 0.1667, 95% CI [0.02086, 0.4841] over 12 case_id(s); claimed range [0.05, 0.8]: UNVERIFIABLE. the exact 95% Clopper-Pearson CI [0.02086, 0.4841] for the share = 0.1667 (2 of 12 case_id(s) pass, 0 dropped as missing; exact two-sided binomial p = 0.0386 against 0.5), 12 independent case_id(s), nothing resampled straddles a bound of the claimed range [0.05, 0.8]; the data cannot tell which side the value is on

System claimcheck_benchmark; 12 rows, level toy; data calibration: data/interval_calibration.csv

The canvas: x axis calibration.permuted_match (1), y axis calibration.permuted_match (1). 12 points from data/interval_calibration.csv; one point is one row. 12 case_id(s), one colour per case_id, each named in the key (matplotlib tab20). The value is spread over the case_id on the x axis, which is the axis the interval is taken over, not a second measured quantity. The horizontal lines, each at 0.6 pt, are claimed lower bound at 0.05; claimed upper bound at 0.8; estimate at 0.166667. No error bars are drawn: the interval in the result line above belongs to the claim, not to a point.
