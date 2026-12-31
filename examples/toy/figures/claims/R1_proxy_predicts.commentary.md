# R1_proxy_predicts

Claimed at 0.9 BEFORE looking at the data. If the interval excludes 0.9 the prediction was wrong, in whichever direction.

pearson r = +0.936, 95% CI [+0.912, +0.959] over 10 batch(s), p < 0.0005, R² = 0.877 (on values); claimed +0.90: REFUTED. claimed 0.9 lies OUTSIDE the 95% CI [0.912, 0.959] for r = 0.936, resampling 10 batch(s)

System widget_proxy; 100 rows; data runs: data/measurements.csv

The canvas: x axis runs.cheap_score (1), y axis runs.slow_measure_kJ (kJ/mol). 100 points from data/measurements.csv; one point is one row. 10 batch(s), one colour per batch, each named in the key. No reference line is drawn. No error bars are drawn, because the interval belongs to the claim and not to a point.
