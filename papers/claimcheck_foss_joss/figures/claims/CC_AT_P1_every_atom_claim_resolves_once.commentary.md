# CC_AT_P1_every_atom_claim_resolves_once

PREDICTION: every claim reference in config/atoms.toml resolves to one exact relationship in its live results/claims.json file.

fraction = 1, 95% CI [1, 1] over 5 atom(s); claimed range [1, 1]: AGREES. the 95% CI [1, 1] for fraction = 1, resampling 5 atom(s) lies within the claimed range [1, 1]

System claimcheck_foss_joss; 30 rows, level test_case; data atom_refs: stage1_atoms/data/claim_refs.csv

The canvas: x axis atom_refs.resolves (dimensionless), y axis atom_refs.resolves (dimensionless). 30 points from stage1_atoms/data/claim_refs.csv; one point is one row. 5 atom(s), one colour per atom, each named in the key (matplotlib tab20). The value is spread over the atom on the x axis, which is the axis the interval is taken over, not a second measured quantity. The horizontal lines, each at 0.6 pt, are claimed lower bound at 1; claimed upper bound at 1; estimate at 1. No error bars are drawn: the interval in the result line above belongs to the claim, not to a point.
