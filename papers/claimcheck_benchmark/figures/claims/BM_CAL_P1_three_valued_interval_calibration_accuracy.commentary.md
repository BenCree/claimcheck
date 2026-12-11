# BM_CAL_P1_three_valued_interval_calibration_accuracy

PREDICTION: all 12 controlled calibration scenarios across agrees, refuted, and unverifiable cluster-resampling regimes match their exact theoretical verdict (12 of 12 gives [0.735, 1.0]).

binomial_count = 1, 95% CI [0.7354, 1] over 12 case_id(s); claimed range [0.6, 1]: AGREES. the exact 95% Clopper-Pearson CI [0.7354, 1] for the share = 1 (12 of 12 case_id(s) pass, 0 dropped as missing; exact two-sided binomial p = 0.000488 against 0.5), 12 independent case_id(s), nothing resampled lies within the claimed range [0.6, 1]

System claimcheck_benchmark; 12 rows, level toy; data calibration: data/interval_calibration.csv

The canvas: x axis calibration.matches_truth (1), y axis calibration.matches_truth (1). 12 points from data/interval_calibration.csv; one point is one row. 12 case_id(s), one colour per case_id, each named in the key (matplotlib tab20). The value is spread over the case_id on the x axis, which is the axis the interval is taken over, not a second measured quantity. The horizontal lines, each at 0.6 pt, are claimed lower bound at 0.6; claimed upper bound at 1; estimate at 1. No error bars are drawn: the interval in the result line above belongs to the claim, not to a point.
