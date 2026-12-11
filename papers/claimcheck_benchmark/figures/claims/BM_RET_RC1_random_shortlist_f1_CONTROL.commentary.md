# BM_RET_RC1_random_shortlist_f1_CONTROL

RANDOM CONTROL: a seeded random 15-compound shortlist scores near the ~0.26 chance F1 baseline.

f1 = 0.1935, 95% CI [0, 0.3871] over 60 compound_id(s); claimed range [0, 0.55]: AGREES. the 95% CI [0, 0.3871] for f1 = 0.1935, resampling 60 compound_id(s) lies within the claimed range [0, 0.55]

System claimcheck_benchmark; 60 rows, level test_case; data retrieval: data/retrieval_shortlist.csv

The canvas: x axis retrieval.random_shortlist (1), y axis retrieval.active_truth (1). 60 points from data/retrieval_shortlist.csv; one point is one row. 60 compound_id(s), all points one colour, because more than 20 colours cannot be read. The straight line is y = x, at 0.6 pt; both columns are in 1. No error bars are drawn: the interval in the result line above belongs to the claim, not to a point.
