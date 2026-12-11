# BM_PSDI_P1_plain_dcat_25_shacl_violations_resolved

PREDICTION: all 25 SHACL violations raised by pyshacl on plain DCAT against vendored PSDI shapes are resolved with zero real violations by claimcheck.psdi (25 of 25 gives [0.863, 1.0]).

binomial_count = 1, 95% CI [0.8518, 1] over 23 record_id(s); claimed range [0.75, 1]: AGREES. the exact 95% Clopper-Pearson CI [0.8518, 1] for the share = 1 (23 of 23 record_id(s) pass, 0 dropped as missing; exact two-sided binomial p = 2.38e-07 against 0.5), 23 independent record_id(s), nothing resampled lies within the claimed range [0.75, 1]

System claimcheck_benchmark; 23 rows, level test_case; data psdi_gap: data/psdi_shacl_violations.csv

The canvas: x axis psdi_gap.resolved_in_psdi (1), y axis psdi_gap.resolved_in_psdi (1). 23 points from data/psdi_shacl_violations.csv; one point is one row. 23 record_id(s), all points one colour, because more than 20 colours cannot be read. The value is spread over the record_id on the x axis, which is the axis the interval is taken over, not a second measured quantity. The horizontal lines, each at 0.6 pt, are claimed lower bound at 0.75; claimed upper bound at 1; estimate at 1. No error bars are drawn: the interval in the result line above belongs to the claim, not to a point.
