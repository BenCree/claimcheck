# BM_CONF_P1_published_formats_validate_and_read_back

PREDICTION: all eight published format and readback checks (Croissant mlcroissant record load, DCAT dereference, PSDI SHACL conformance, RDF graph triples, EVI axioms, RO-Crate roc-validator, RFC 8259 open-range null JSON, and broken-URL refusal) pass (8 of 8 gives [0.631, 1.0]).

binomial_count = 0.875, 95% CI [0.4735, 0.9968] over 8 record_id(s); claimed range [0.5, 1]: UNVERIFIABLE. the exact 95% Clopper-Pearson CI [0.4735, 0.9968] for the share = 0.875 (7 of 8 record_id(s) pass, 0 dropped as missing; exact two-sided binomial p = 0.0703 against 0.5), 8 independent record_id(s), nothing resampled straddles a bound of the claimed range [0.5, 1]; the data cannot tell which side the value is on

System claimcheck_benchmark; 8 rows, level test_case; data conformance: data/metadata_conformance.csv

The canvas: x axis conformance.conform_ok (1), y axis conformance.conform_ok (1). 8 points from data/metadata_conformance.csv; one point is one row. 8 record_id(s), one colour per record_id, each named in the key (matplotlib tab20). The value is spread over the record_id on the x axis, which is the axis the interval is taken over, not a second measured quantity. The horizontal lines, each at 0.6 pt, are claimed lower bound at 0.5; claimed upper bound at 1; estimate at 0.875. No error bars are drawn: the interval in the result line above belongs to the claim, not to a point.
