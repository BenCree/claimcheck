# CC_AT_B1_every_atom_section_within_budget

PREDICTION: summed atom word budgets fit every section budget in config/budget.toml.

fraction = 1, 95% CI [1, 1] over 10 section(s); claimed range [1, 1]: AGREES. the 95% CI [1, 1] for fraction = 1, resampling 10 section(s) lies within the claimed range [1, 1]

System claimcheck_foss_joss; 10 rows, level test_case; data atom_sections: stage1_atoms/data/sections.csv

The canvas: x axis atom_sections.within (dimensionless), y axis atom_sections.within (dimensionless). 10 points from stage1_atoms/data/sections.csv; one point is one row. 10 section(s), one colour per section, each named in the key (matplotlib tab20). The value is spread over the section on the x axis, which is the axis the interval is taken over, not a second measured quantity. The horizontal lines, each at 0.6 pt, are claimed lower bound at 1; claimed upper bound at 1; estimate at 1. No error bars are drawn: the interval in the result line above belongs to the claim, not to a point.
