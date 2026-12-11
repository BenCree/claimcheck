# Claimcheck Empirical Benchmark Suite

This Claimcheck experiment generates the upstream empirical data tables, statistical verdicts, and figures for the Claimcheck FOSS software article and JOSS paper.

## Scope

The workflow evaluates standard-library isolation, three-valued interval calibration, Westfall-Young and Holm multiplicity families, binary shortlist retrieval confusion counts, PSDI SHACL conformance, multi-format metadata readback, two-sided Snakemake provenance checks, default phosphor HTML dashboards, and mammalian cryptochrome CRY1 and CRY2 isoform selectivity. Every claim is pre-registered in `context.toml` and recomputed via `claimcheck.relate`.

## Reproduce

```bash
cd /home/ben/code/claimcheck/papers/claimcheck_benchmark
snakemake -n all
DISPLAY= CLAIMCHECK_OPEN_DASHBOARD=0 snakemake -c2 all
python -m claimcheck.validate . --check
python -m claimcheck.scrutiny . --check
python -m claimcheck.grading . --origins
python -m claimcheck.grading . --check
```

## Outputs

| Artifact | Path |
|---|---|
| Adjudicated claim ledger | `/home/ben/code/claimcheck/papers/claimcheck_benchmark/results/claims.json` |
| Croissant dataset manifest | `/home/ben/code/claimcheck/papers/claimcheck_benchmark/results/croissant.json` |
| RDF evidence graph | `/home/ben/code/claimcheck/papers/claimcheck_benchmark/results/graph.ttl` |
| Phosphor HTML dashboard | `/home/ben/code/claimcheck/papers/claimcheck_benchmark/results/dashboard.html` |
| Benchmark figures and sidecars | `/home/ben/code/claimcheck/papers/claimcheck_benchmark/figures/` |
