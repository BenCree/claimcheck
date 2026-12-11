# BM_CRY_KA3_heavy_atom_self_auroc_diff_KNOWN_ANSWER

KNOWN ANSWER: paired AUROC difference of heavy-atom count minus an exact copy of itself equals 0.0 with zero-width paired interval.

roc_auc_difference = +0.000, 95% CI [+0.000, +0.000] over 38 cluster_id(s), p = 1; claimed +0.00: AGREES. claimed 0.0 lies within the 95% CI [0.000, 0.000] for r = 0.000, resampling 38 cluster_id(s)

System claimcheck_benchmark; 247 rows, level reference; data cry_sar: data/cry_sar.csv

The canvas: x axis false positive rate (1), y axis true positive rate (1). Two ROC curves over the same 247 rows from data/cry_sar.csv, of which 60 carry the positive label cry_sar.is_sub200nm_hit; one vertex is one distinct score value, and a block of tied scores is one step. The solid dark line is n_heavy_atoms (atoms) and the dashed grey line is n_heavy_atoms_copy (atoms), both read higher-is-active; each is named in the key. The dotted diagonal is chance, AUROC 0.5, which both curves are read against. The claim is the SIGNED AREA BETWEEN THE TWO CURVES, positive where n_heavy_atoms lies above n_heavy_atoms_copy; its interval is the paired bootstrap over 38 cluster_id(s), stated in the result line above and not drawn on the canvas. No error bars are drawn: a curve is one pass over all the rows, and the interval belongs to the difference of the two areas, not to any point on either curve.
