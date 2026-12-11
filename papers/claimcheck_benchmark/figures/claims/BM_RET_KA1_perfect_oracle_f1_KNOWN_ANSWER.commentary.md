# BM_RET_KA1_perfect_oracle_f1_KNOWN_ANSWER

KNOWN ANSWER: binary truth evaluated against itself achieves F1 = 1.0 with zero false positives and zero false negatives.

f1 = 1, 95% CI [1, 1] over 60 compound_id(s); claimed range [0.99, 1]: AGREES. the 95% CI [1, 1] for f1 = 1, resampling 60 compound_id(s) lies within the claimed range [0.99, 1]

System claimcheck_benchmark; 60 rows, level test_case; data retrieval: data/retrieval_shortlist.csv

Two-panel figure over 60 observations from data/retrieval_shortlist.csv (60 compound_id(s)). Panel a: frequency histogram of retrieval.active_truth (1) with uniform reference line. Panel b: running average vs number of observations (1 to 60) with claimed value/bounds, final estimate, and shaded 95% CI band.
