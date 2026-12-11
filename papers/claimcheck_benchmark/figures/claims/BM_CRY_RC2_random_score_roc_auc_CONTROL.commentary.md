# BM_CRY_RC2_random_score_roc_auc_CONTROL

RANDOM CONTROL: seeded uniform random score (seed 20261205) agrees with chance AUROC = 0.5.

roc_auc = +0.512, 95% CI [+0.450, +0.575] over 38 cluster_id(s), p = 0.86; claimed +0.50: AGREES. claimed 0.5 lies within the 95% CI [0.450, 0.575] for r = 0.512, resampling 38 cluster_id(s)

System claimcheck_benchmark; 247 rows, level reference; data cry_sar: data/cry_sar.csv

The canvas: x axis false positive rate (1), y axis true positive rate (1). ROC curve over 247 points from data/cry_sar.csv for random_score (1), with the dotted chance diagonal at AUROC 0.5. No error bars are drawn: the interval in the result line above belongs to the claim, not to a point.
