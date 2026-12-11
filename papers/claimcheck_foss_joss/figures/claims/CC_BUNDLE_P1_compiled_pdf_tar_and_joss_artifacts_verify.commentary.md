# CC_BUNDLE_P1_compiled_pdf_tar_and_joss_artifacts_verify

PREDICTION: all eight compiled deliverable checks (manuscript Markdown, four-pass manuscript PDF, self-contained LaTeX tarball, JOSS paper.md YAML and token lint, JOSS paper.bib citation parity, four-pass JOSS paper.pdf, 300-dpi figure and sidecar audit, and upstream claims.json sha256 provenance) pass (8 of 8 gives [0.631, 1.0]).

binomial_count = 1, 95% CI [0.6306, 1] over 8 record_id(s); claimed range [0.5, 1]: AGREES. the exact 95% Clopper-Pearson CI [0.6306, 1] for the share = 1 (8 of 8 record_id(s) pass, 0 dropped as missing; exact two-sided binomial p = 0.00781 against 0.5), 8 independent record_id(s), nothing resampled lies within the claimed range [0.5, 1]

System claimcheck_foss_joss; 8 rows, level test_case; data bundle_checks: data/bundle_checks.csv

The canvas: x axis bundle_checks.bundle_ok (dimensionless), y axis bundle_checks.bundle_ok (dimensionless). 8 points from data/bundle_checks.csv; one point is one row. 8 record_id(s), one colour per record_id, each named in the key (matplotlib tab20). The value is spread over the record_id on the x axis, which is the axis the interval is taken over, not a second measured quantity. The horizontal lines, each at 0.6 pt, are claimed lower bound at 0.5; claimed upper bound at 1; estimate at 1. No error bars are drawn: the interval in the result line above belongs to the claim, not to a point.
