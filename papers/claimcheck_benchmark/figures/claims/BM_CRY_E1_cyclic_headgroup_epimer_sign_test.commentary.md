# BM_CRY_E1_cyclic_headgroup_epimer_sign_test

PREDICTION: across matched cyclic-headgroup epimers in AID 1797653, the (@@) ring configuration outcompetes its (@) epimer across independent scaffold connectivity blocks.

sign_test = 1, 95% CI [1, 1] over 13 block_id(s); claimed range [0.65, 1]: AGREES. the 95% CI [1, 1] for sign_test = 1 (13 of 13 block_id(s) are the event, exact two-sided binomial p = 0.000244 against 0.5), resampling 13 block_id(s) lies within the claimed range [0.65, 1]

System claimcheck_benchmark; 15 rows, level reference; data cry_epimers: data/cry_epimers.csv

The canvas: x axis cry_epimers.delta_pec50_at2_minus_at1 (pEC50), y axis cry_epimers.delta_pec50_at2_minus_at1 (pEC50). 15 points from data/cry_epimers.csv; one point is one row. 13 block_id(s), one colour per block_id, each named in the key (matplotlib tab20). The value is spread over the block_id on the x axis, which is the axis the interval is taken over, not a second measured quantity. The horizontal lines, each at 0.6 pt, are claimed lower bound at 0.65; claimed upper bound at 1; estimate at 1. No error bars are drawn: the interval in the result line above belongs to the claim, not to a point.
