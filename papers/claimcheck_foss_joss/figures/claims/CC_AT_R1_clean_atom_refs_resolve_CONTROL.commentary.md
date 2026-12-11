# CC_AT_R1_clean_atom_refs_resolve_CONTROL

RANDOM CONTROL: eight clean claim references resolve uniquely in ../claimcheck_benchmark/results/claims.json (8 of 8 gives [0.631, 1.0]).

binomial_count = 1, 95% CI [0.6306, 1] over 8 atom(s); claimed range [0.5, 1]: AGREES. the exact 95% Clopper-Pearson CI [0.6306, 1] for the share = 1 (8 of 8 atom(s) pass, 0 dropped as missing; exact two-sided binomial p = 0.00781 against 0.5), 8 independent atom(s), nothing resampled lies within the claimed range [0.5, 1]

System claimcheck_foss_joss; 8 rows, level toy; data planted_atoms_clean: data/planted_atoms_clean.csv

The canvas: x axis planted_atoms_clean.resolves (dimensionless), y axis planted_atoms_clean.resolves (dimensionless). 8 points from data/planted_atoms_clean.csv; one point is one row. 8 atom(s), one colour per atom, each named in the key (matplotlib tab20). The value is spread over the atom on the x axis, which is the axis the interval is taken over, not a second measured quantity. The horizontal lines, each at 0.6 pt, are claimed lower bound at 0.5; claimed upper bound at 1; estimate at 1. No error bars are drawn: the interval in the result line above belongs to the claim, not to a point.
