# BM_PROV_K1_planted_provenance_and_scrutiny_defects_detected_KNOWN_ANSWER

KNOWN ANSWER: all ten planted Snakemake provenance, missing-column, cannot-fail, refuted-control, and prose-conflict defects are caught (10 of 10 gives [0.692, 1.0]).

binomial_count = 1, 95% CI [0.6915, 1] over 10 fixture_id(s); claimed range [0.6, 1]: AGREES. the exact 95% Clopper-Pearson CI [0.6915, 1] for the share = 1 (10 of 10 fixture_id(s) pass, 0 dropped as missing; exact two-sided binomial p = 0.00195 against 0.5), 10 independent fixture_id(s), nothing resampled lies within the claimed range [0.6, 1]

System claimcheck_benchmark; 10 rows, level toy; data prov_bad: data/provenance_planted_defects.csv

The canvas: x axis prov_bad.detected (1), y axis prov_bad.detected (1). 10 points from data/provenance_planted_defects.csv; one point is one row. 10 fixture_id(s), one colour per fixture_id, each named in the key (matplotlib tab20). The value is spread over the fixture_id on the x axis, which is the axis the interval is taken over, not a second measured quantity. The horizontal lines, each at 0.6 pt, are claimed lower bound at 0.6; claimed upper bound at 1; estimate at 1. No error bars are drawn: the interval in the result line above belongs to the claim, not to a point.
