"""`tie_tol`: before values are ranked they are rounded to multiples of it, so that noise does not decide their order.

Repeats that should give one and the same number often differ in the ninth decimal. Ranked as they
are, they stand in some random order, the rank correlation falls below 1, and a claim of exactly 1
is refuted for no reason.
"""

from __future__ import annotations

import random
from pathlib import Path

from claimcheck.relate import AGREES, REFUTED, UNVERIFIABLE, check


def project(
    tmp_path: Path, rels: str, step: float = 1.0, noise: float = 1e-9, groups: int = 3, seeds: int = 4
) -> Path:
    """`groups` problems with `seeds` estimates each, which are the truth but for noise of at most `noise`."""
    rng = random.Random(7)
    lines = ["problem,truth,estimate"]
    for g in range(groups):
        for _s in range(seeds):
            lines.append(f"p{g},{g * step},{g * step + rng.uniform(-noise, noise)}")
    (tmp_path / "d.csv").write_text("\n".join(lines) + "\n")
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "t"\n\n[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\n\n'
        '[[variables]]\ndataset = "d"\nname = "truth"\nunit = "kT"\n\n[[variables]]\ndataset = "d"\nname = "estimate"\nunit = "kT"\n\n'
        + rels
    )
    return tmp_path


def rel(extra: str = "", method: str = "spearman") -> str:
    return (
        f'[[relationships]]\nid = "ka"\nx = "d.truth"\ny = "d.estimate"\nkind = "correlation"\nmethod = "{method}"\nclaimed = 1.0\n'
        f'resampling_unit = "problem"\n{extra}\n'
    )


def verdict(tmp_path: Path, rels: str, **kw) -> dict:
    return check(project(tmp_path, rels, **kw))["relationships"][0]


def test_with_tie_tol_noise_ties_give_rho_one_and_agree(tmp_path):
    v = verdict(tmp_path, rel("tie_tol = 1e-6"))
    assert v["estimate"] == 1.0 and v["verdict"] == AGREES and v["tie_tol"] == 1e-6


def test_without_tie_tol_the_same_data_is_refuted_below_one(tmp_path):
    v = verdict(tmp_path, rel())
    assert v["estimate"] < 1.0 and v["verdict"] == REFUTED and "tie_tol" not in v


def test_values_that_really_differ_are_not_merged(tmp_path):
    # Groups 1 and 2 are the wrong way round by 1e-3. That is far more than the tie_tol of 1e-6, so it is no noise.
    (tmp_path / "d.csv").write_text(
        "problem,truth,estimate\n"
        + "\n".join(
            f"p{g},{g},{e}"
            for g, e in [(0, 0.0), (0, 0.0), (1, 2.0), (1, 2.0), (2, 1.999), (2, 1.999), (3, 3.0), (3, 3.0)]
        )
        + "\n"
    )
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "t"\n\n[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\n\n'
        '[[variables]]\ndataset = "d"\nname = "truth"\nunit = "kT"\n\n[[variables]]\ndataset = "d"\nname = "estimate"\nunit = "kT"\n\n'
        + rel("tie_tol = 1e-6")
    )
    v = check(tmp_path)["relationships"][0]
    assert v["estimate"] < 1.0 and v["tie_tol"] == 1e-6


def test_a_tie_tol_larger_than_the_difference_does_merge_it(tmp_path):
    """The estimates 1.0 and 1.001 are in the right order. A tie_tol of 0.1 makes them equal, so the
    correlation is no longer 1."""
    (tmp_path / "d.csv").write_text(
        "problem,truth,estimate\n"
        + "\n".join(
            f"p{g},{g},{e}" for g, e in [(0, 0.0), (1, 1.0), (1, 1.0), (2, 1.001), (2, 1.001), (3, 3.0), (4, 4.0)]
        )
        + "\n"
    )
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "t"\n\n[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\n\n'
        '[[variables]]\ndataset = "d"\nname = "truth"\nunit = "kT"\n\n[[variables]]\ndataset = "d"\nname = "estimate"\nunit = "kT"\n\n'
        + rel("tie_tol = 0.1")
    )
    v = check(tmp_path)["relationships"][0]
    assert v["tie_tol"] == 0.1 and v["estimate"] < 1.0


def test_tie_tol_is_refused_for_pearson_and_for_nonpositive_values(tmp_path):
    for tol, method in (("1e-6", "pearson"), ("0.0", "spearman"), ("-1.0", "spearman")):
        v = verdict(tmp_path, rel(f"tie_tol = {tol}", method=method))
        assert v["verdict"] == UNVERIFIABLE and f"tie_tol = {float(tol)!r} is not accepted" in v["why"], v["why"]
