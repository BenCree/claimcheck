# BM_CONF_K1_malformed_metadata_twins_refused_KNOWN_ANSWER

KNOWN ANSWER: all eight malformed metadata, checksum, join-fanout, and incompatible-unit twins are refused (0 of 8 accepted gives [0.0, 0.369]).

binomial_count = 0, 95% CI [0, 0.3694] over 8 record_id(s); claimed range [0, 0.5]: AGREES. the exact 95% Clopper-Pearson CI [0, 0.3694] for the share = 0 (0 of 8 record_id(s) pass, 0 dropped as missing; exact two-sided binomial p = 0.00781 against 0.5), 8 independent record_id(s), nothing resampled lies within the claimed range [0, 0.5]

System claimcheck_benchmark; 8 rows, level toy; data conformance_bad: data/metadata_planted_bad.csv

The canvas: x axis conformance_bad.accepted (1), y axis conformance_bad.accepted (1). 8 points from data/metadata_planted_bad.csv; one point is one row. 8 record_id(s), one colour per record_id, each named in the key (matplotlib tab20). The value is spread over the record_id on the x axis, which is the axis the interval is taken over, not a second measured quantity. The horizontal lines, each at 0.6 pt, are claimed lower bound at 0; claimed upper bound at 0.5; estimate at 0. No error bars are drawn: the interval in the result line above belongs to the claim, not to a point.
