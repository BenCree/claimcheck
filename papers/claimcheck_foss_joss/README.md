# Claimcheck Full FOSS Software Article and Companion JOSS Paper

This Claimcheck publishing experiment compiles both the full Claimcheck open-source software manuscript and the companion Journal of Open Source Software (JOSS) submission from one shared atomic claim ledger and token dictionary.

## Grounding and Verification

Every printed measurement, confidence interval, cohort count, p value, R squared, confusion count, and verdict resolves at build time from `/home/ben/code/claimcheck/papers/claimcheck_benchmark/results/claims.json`. Every software version and protocol constant resolves from `config/constants.toml` with its source path. Two-sided planted defect fixtures and clean token controls verify prose linting, token coverage, four-pass LaTeX compilation, and root `paper/` synchronization through `results/claims.json`.

## Reproduce

```bash
cd /home/ben/code/claimcheck/papers/claimcheck_foss_joss
snakemake -n all
DISPLAY= CLAIMCHECK_OPEN_DASHBOARD=0 snakemake -c2 all
python -m claimcheck.validate . --check
python -m claimcheck.scrutiny . --check
python -m claimcheck.grading . --origins
python -m claimcheck.grading . --check
```

## Outputs

| Deliverable | Path |
|---|---|
| Full FOSS article (PDF) | `/home/ben/code/claimcheck/papers/claimcheck_foss_joss/results/claimcheck_foss_article.pdf` |
| Full FOSS article (Markdown) | `/home/ben/code/claimcheck/papers/claimcheck_foss_joss/results/claimcheck_foss_article.md` |
| Full FOSS article (LaTeX archive) | `/home/ben/code/claimcheck/papers/claimcheck_foss_joss/results/claimcheck_foss_article_latex.tar.gz` |
| Companion JOSS paper (PDF) | `/home/ben/code/claimcheck/papers/claimcheck_foss_joss/results/joss/paper.pdf` |
| Companion JOSS paper (Markdown) | `/home/ben/code/claimcheck/papers/claimcheck_foss_joss/results/joss/paper.md` |
| Root OpenJournals JOSS bundle | `/home/ben/code/claimcheck/paper/paper.md` |
| Publishing claim ledger | `/home/ben/code/claimcheck/papers/claimcheck_foss_joss/results/claims.json` |
| Phosphor HTML dashboard | `/home/ben/code/claimcheck/papers/claimcheck_foss_joss/results/dashboard.html` |
