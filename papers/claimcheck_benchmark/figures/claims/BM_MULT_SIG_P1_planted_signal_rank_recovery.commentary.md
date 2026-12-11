# BM_MULT_SIG_P1_planted_signal_rank_recovery

POSITIVE CONTROL: planted monotone predictor x_signal recovers strong positive Spearman correlation with y_signal across 40 clusters.

spearman r = +0.936, 95% CI [+0.865, +0.966] over 40 cluster_id(s), p < 0.0005, R² = 0.876 (on ranks); claimed range [0.55, 0.99]: AGREES. the 95% CI [0.865, 0.966] for r = 0.936, resampling 40 cluster_id(s) lies within the claimed range [0.55, 0.99]

System claimcheck_benchmark; 40 rows, level toy; data mult: data/multiplicity_family.csv

The canvas: x axis mult.x_signal (1), y axis mult.y_signal (1). 40 points from data/multiplicity_family.csv; one point is one row. 40 cluster_id(s), all points one colour, because more than 20 colours cannot be read. The straight line is y = x, at 0.6 pt; both columns are in 1. No error bars are drawn: the interval in the result line above belongs to the claim, not to a point.
