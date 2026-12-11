# BM_RET_F1_P1_shortlist_f1_with_confusion_counts

PREDICTION: shortlist binary retrieval F1 across 60 compounds resolves cleanly within [0.50, 0.98] while emitting exact TP, FP, FN, TN, precision, and recall fields.

f1 = 0.7742, 95% CI [0.5833, 0.9231] over 60 compound_id(s); claimed range [0.5, 0.98]: AGREES. the 95% CI [0.5833, 0.9231] for f1 = 0.7742, resampling 60 compound_id(s) lies within the claimed range [0.5, 0.98]

System claimcheck_benchmark; 60 rows, level test_case; data retrieval: data/retrieval_shortlist.csv

The canvas: x axis retrieval.shortlist_pred (1), y axis retrieval.active_truth (1). 60 points from data/retrieval_shortlist.csv; one point is one row. 60 compound_id(s), all points one colour, because more than 20 colours cannot be read. The straight line is y = x, at 0.6 pt; both columns are in 1. No error bars are drawn: the interval in the result line above belongs to the claim, not to a point.
