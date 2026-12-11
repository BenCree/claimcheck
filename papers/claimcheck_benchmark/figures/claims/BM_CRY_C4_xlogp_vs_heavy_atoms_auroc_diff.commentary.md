# BM_CRY_C4_xlogp_vs_heavy_atoms_auroc_diff

Paired bootstrap AUROC(xlogp) minus AUROC(n_heavy_atoms) for sub-200 nM hit enrichment on identical ChEMBL4257306 rows, carrying heavy-atom count as the molecular-size baseline.

roc_auc_difference = +0.150, 95% CI [+0.068, +0.247] over 38 cluster_id(s), p < 0.0005; claimed range [-0.35, 0.35]: AGREES. the 95% CI [0.068, 0.247] for r = 0.150, resampling 38 cluster_id(s) lies within the claimed range [-0.35, 0.35]

System claimcheck_benchmark; 247 rows, level reference; data cry_sar: data/cry_sar.csv

The canvas: x axis false positive rate (1), y axis true positive rate (1). Two ROC curves over the same 247 rows from data/cry_sar.csv, of which 60 carry the positive label cry_sar.is_sub200nm_hit; one vertex is one distinct score value, and a block of tied scores is one step. The solid dark line is xlogp (1) and the dashed grey line is n_heavy_atoms (atoms), both read higher-is-active; each is named in the key. The dotted diagonal is chance, AUROC 0.5, which both curves are read against. The claim is the SIGNED AREA BETWEEN THE TWO CURVES, positive where xlogp lies above n_heavy_atoms; its interval is the paired bootstrap over 38 cluster_id(s), stated in the result line above and not drawn on the canvas. No error bars are drawn: a curve is one pass over all the rows, and the interval belongs to the difference of the two areas, not to any point on either curve.
