# CC_PV_P3_manuscript_sections_fit_word_budget

PREDICTION: at least four fifths of counted manuscript sections stay within their declared word budgets while total words stay at most 10,000 and Abstract words stay at most 300.

fraction = 1, 95% CI [1, 1] over 10 section(s); claimed range [0.8, 1]: AGREES. the 95% CI [1, 1] for fraction = 1, resampling 10 section(s) lies within the claimed range [0.8, 1]

System claimcheck_foss_joss; 10 rows, level test_case; data sections: data/sections.csv

The canvas: x axis sections.within (dimensionless), y axis sections.within (dimensionless). 10 points from data/sections.csv; one point is one row. 10 section(s), one colour per section, each named in the key (matplotlib tab20). The value is spread over the section on the x axis, which is the axis the interval is taken over, not a second measured quantity. The horizontal lines, each at 0.6 pt, are claimed lower bound at 0.8; claimed upper bound at 1; estimate at 1. No error bars are drawn: the interval in the result line above belongs to the claim, not to a point.
