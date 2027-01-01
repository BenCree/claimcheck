"""claimcheck: recompute the claim, do not read it.

A project is a folder with data and a file `context.toml`, which says what the data are and what somebody claims about
them. In that folder, `python -m claimcheck.relate .` computes the claims again and says which of them hold, and
`python -m claimcheck.dashboard .` shows the result as a page. The Snakemake rules in `claimcheck.workflow` do both,
and the rest, when the data or the claims have changed.

In Python, `from claimcheck.relate import check` gives you the function that does it. It takes the folder and returns
the verdicts.
"""

__version__ = "0.1.1"
