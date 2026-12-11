# BM_CRY_S4_selective_complexes_trp_rotamer

PREDICTION: across nine independent isoform-selective CRY1/CRY2 co-crystal PDB entries, CRY1-selective complexes occupy Trp chi2 < 0 deg and CRY2-selective complexes occupy Trp chi2 > 0 deg.

binomial_count = 1, 95% CI [0.6637, 1] over 9 pdb_id(s); claimed range [0.6, 1]: AGREES. the exact 95% Clopper-Pearson CI [0.6637, 1] for the share = 1 (9 of 9 pdb_id(s) pass, 0 dropped as missing; exact two-sided binomial p = 0.00391 against 0.5), 9 independent pdb_id(s), nothing resampled lies within the claimed range [0.6, 1]

System claimcheck_benchmark; 9 rows, level reference; data cry_pdbs: data/cry_selective_pdbs.csv

The canvas: x axis cry_pdbs.matches_rotamer_rule (1), y axis cry_pdbs.matches_rotamer_rule (1). 9 points from data/cry_selective_pdbs.csv; one point is one row. 9 pdb_id(s), one colour per pdb_id, each named in the key (matplotlib tab20). The value is spread over the pdb_id on the x axis, which is the axis the interval is taken over, not a second measured quantity. The horizontal lines, each at 0.6 pt, are claimed lower bound at 0.6; claimed upper bound at 1; estimate at 1. No error bars are drawn: the interval in the result line above belongs to the claim, not to a point.
