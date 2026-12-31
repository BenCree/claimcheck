# R3_proxy_error_has_no_sign

A sign test, the value claim that carries a p. Each batch contributes one sign, the majority over its ten samples, and the estimate is the share of batches in which the proxy over-reads.

sign_test = 0.75, 95% CI [0.375, 1] over 8 batch(s); claimed 0.5: UNVERIFIABLE. claimed 0.5 lies within the 95% CI [0.375, 1] for sign_test = 0.75 (6 of 8 batch(s) count as yes, exact two-sided binomial p = 0.289 against 0.5), resampling 8 batch(s), but the interval is 0.625 wide, over the 0.5 that is half of what sign_test can span, so it holds claims that contradict each other. The data cannot tell, which is not the same as the claim holding; max_ci_width sets another limit. 2 batch(s) left out as ties: as many rows for as against

System widget_proxy; 100 rows; data runs: data/measurements.csv

The canvas: x axis batch, y axis runs.proxy_error (1). 100 points from data/measurements.csv; one point is one row. 10 batch(s), one colour per batch, each named in the key. The value is spread over the batch on the x axis, which is the axis the interval is taken over, not a second measured quantity. The horizontal lines are claimed at 0.5; estimate at 0.75. No error bars are drawn, because the interval belongs to the claim and not to a point.
