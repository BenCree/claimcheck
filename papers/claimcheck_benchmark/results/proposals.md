# Open Questions and Proposed Experiments: claimcheck_benchmark

Directory: `/home/ben/code/claimcheck/papers/claimcheck_benchmark`  
Questions: 4 open (0 answered, 4 total)

## Q_UNVERIFIABLE_BM_CAL_RC1_permuted_verdict_labels_CONTROL [unverifiable]

**Question**: Claim `BM_CAL_RC1_permuted_verdict_labels_CONTROL` (binomial_count) returned unverifiable: the exact 95% Clopper-Pearson CI [0.02086, 0.4841] for the share = 0.1667 (2 of 12 case_id(s) pass, 0 dropped as missing; exact two-sided binomial p = 0.0386 against 0.5), 12 independent case_id(s), nothing resampled straddles a bound of the claimed range [0.05, 0.8]; the data cannot tell which side the value is on. What cohort size, resampling unit, or estimator change would resolve it?

**Answer**: *(unanswered; link an LLM via `--llm` or answer via `claimcheck.mcp_server`)*

## Q_UNVERIFIABLE_BM_RET_PREC_P2_shortlist_precision [unverifiable]

**Question**: Claim `BM_RET_PREC_P2_shortlist_precision` (precision) returned unverifiable: the 95% CI [0.5789, 1] for precision = 0.8, resampling 60 compound_id(s) straddles a bound of the claimed range [0.5, 0.99]; the data cannot tell which side the value is on. What cohort size, resampling unit, or estimator change would resolve it?

**Answer**: *(unanswered; link an LLM via `--llm` or answer via `claimcheck.mcp_server`)*

## Q_UNVERIFIABLE_BM_CONF_P1_published_formats_validate_and_read_back [unverifiable]

**Question**: Claim `BM_CONF_P1_published_formats_validate_and_read_back` (binomial_count) returned unverifiable: the exact 95% Clopper-Pearson CI [0.4735, 0.9968] for the share = 0.875 (7 of 8 record_id(s) pass, 0 dropped as missing; exact two-sided binomial p = 0.0703 against 0.5), 8 independent record_id(s), nothing resampled straddles a bound of the claimed range [0.5, 1]; the data cannot tell which side the value is on. What cohort size, resampling unit, or estimator change would resolve it?

**Answer**: *(unanswered; link an LLM via `--llm` or answer via `claimcheck.mcp_server`)*

## Q_REFUTED_BM_CRY_S1_naive_lid_equals_pocket_ca_shift [refuted]

**Question**: Claim `BM_CRY_S1_naive_lid_equals_pocket_ca_shift` (mean_diff) was refuted: claimed 0.0 lies OUTSIDE the 95% CI [1.157, 2.314] for mean_diff = 1.768, resampling 25 site_id(s). What follow-up experiment tests the cause or revised hypothesis?

**Answer**: *(unanswered; link an LLM via `--llm` or answer via `claimcheck.mcp_server`)*
