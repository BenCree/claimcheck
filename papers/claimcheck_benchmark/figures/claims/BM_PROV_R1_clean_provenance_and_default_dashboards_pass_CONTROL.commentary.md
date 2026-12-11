# BM_PROV_R1_clean_provenance_and_default_dashboards_pass_CONTROL

RANDOM CONTROL: eight clean Snakemake provenance, default dashboard.html grading, live HTTP ETag serving, and --multi campaign dashboard checks produce zero false flags (0 of 8 gives [0.0, 0.369]).

binomial_count = 0, 95% CI [0, 0.3694] over 8 fixture_id(s); claimed range [0, 0.5]: AGREES. the exact 95% Clopper-Pearson CI [0, 0.3694] for the share = 0 (0 of 8 fixture_id(s) pass, 0 dropped as missing; exact two-sided binomial p = 0.00781 against 0.5), 8 independent fixture_id(s), nothing resampled lies within the claimed range [0, 0.5]

System claimcheck_benchmark; 8 rows, level test_case; data prov_clean: data/provenance_clean_controls.csv

The canvas: x axis prov_clean.false_flag (1), y axis prov_clean.false_flag (1). 8 points from data/provenance_clean_controls.csv; one point is one row. 8 fixture_id(s), one colour per fixture_id, each named in the key (matplotlib tab20). The value is spread over the fixture_id on the x axis, which is the axis the interval is taken over, not a second measured quantity. The horizontal lines, each at 0.6 pt, are claimed lower bound at 0; claimed upper bound at 0.5; estimate at 0. No error bars are drawn: the interval in the result line above belongs to the claim, not to a point.
