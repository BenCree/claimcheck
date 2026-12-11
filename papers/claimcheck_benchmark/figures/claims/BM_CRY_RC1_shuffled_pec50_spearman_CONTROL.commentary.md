# BM_CRY_RC1_shuffled_pec50_spearman_CONTROL

RANDOM CONTROL: Spearman rank correlation of pEC50 against a seeded permutation (seed 20261205) agrees with 0.0.

spearman r = +0.015, 95% CI [-0.140, +0.137] over 38 cluster_id(s), p = 0.89, R² = 0.000 (on ranks); claimed +0.00: AGREES. claimed 0.0 lies within the 95% CI [-0.140, 0.137] for r = 0.015, resampling 38 cluster_id(s)

System claimcheck_benchmark; 247 rows, level reference; data cry_sar: data/cry_sar.csv

The canvas: x axis cry_sar.pec50 (pEC50), y axis cry_sar.pec50_shuffled (pEC50). 247 points from data/cry_sar.csv; one point is one row. 38 cluster_id(s), all points one colour, because more than 20 colours cannot be read. The straight line is y = x, at 0.6 pt; both columns are in pEC50. No error bars are drawn: the interval in the result line above belongs to the claim, not to a point.
