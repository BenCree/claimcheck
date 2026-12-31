"""A claim that lies exactly at the end of its interval agrees, and a refutation says how far outside it is.

Two equal columns have a correlation of 1 with the interval [1, 1], and a claim of 1 has to agree with that. When the
interval ends a little below 1, all printed numbers are 1.000 and the claim is still refuted, so the text has to say by
how much.
"""

from __future__ import annotations

from pathlib import Path

from claimcheck import relate


def _project(tmp_path: Path, rows: str, claim: str) -> Path:
    (tmp_path / "d.csv").write_text(rows)
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "t"\n\n[[datasets]]\nid = "d"\norigin = "computed"\n'
        'files = ["d.csv"]\n\n'
        '[[variables]]\ndataset = "d"\nname = "a"\nunit = "1"\n\n'
        '[[variables]]\ndataset = "d"\nname = "b"\nunit = "1"\n\n' + claim
    )
    return tmp_path


def _one(d: dict) -> dict:
    assert len(d["relationships"]) == 1
    return d["relationships"][0]


# ---------------------------------------------------------------------------
# An interval without any width agrees with a claim of exactly that value
# ---------------------------------------------------------------------------


def test_a_known_answer_of_one_on_identical_columns_agrees(tmp_path):
    body = "g,a,b\n" + "".join(f"u{i},{i},{i}\n" for i in range(60))
    proj = _project(
        tmp_path,
        body,
        '[[relationships]]\nid = "KA_identity"\nx = "d.a"\ny = "d.b"\n'
        'kind = "correlation"\nmethod = "spearman"\nclaimed = 1.0\n'
        'resampling_unit = "g"\n',
    )
    r = _one(relate.check(proj))
    assert (r["estimate"], r["ci_lo"], r["ci_hi"]) == (1.0, 1.0, 1.0)
    assert r["verdict"] == "agrees"


def test_a_known_answer_of_minus_one_on_a_reversed_column_agrees(tmp_path):
    """The same at the other end, for a correlation of -1."""
    body = "g,a,b\n" + "".join(f"u{i},{i},{-i}\n" for i in range(60))
    proj = _project(
        tmp_path,
        body,
        '[[relationships]]\nid = "KA_reversed"\nx = "d.a"\ny = "d.b"\n'
        'kind = "correlation"\nmethod = "spearman"\nclaimed = -1.0\n'
        'resampling_unit = "g"\n',
    )
    r = _one(relate.check(proj))
    assert (r["estimate"], r["ci_lo"], r["ci_hi"]) == (-1.0, -1.0, -1.0)
    assert r["verdict"] == "agrees"


def test_a_value_claim_on_a_constant_column_agrees_at_its_zero_width_interval(tmp_path):
    """The mean of a constant column is that constant, and so are both ends of its interval."""
    body = "g,a,b\n" + "".join(f"u{i},7.5,7.5\n" for i in range(20))
    proj = _project(
        tmp_path,
        body,
        '[[relationships]]\nid = "V_constant"\nx = "d.a"\ny = "d.a"\n'
        'kind = "value"\nmethod = "mean"\nclaimed = 7.5\n'
        'resampling_unit = "g"\n',
    )
    r = _one(relate.check(proj))
    assert (r["estimate"], r["ci_lo"], r["ci_hi"]) == (7.5, 7.5, 7.5)
    assert r["verdict"] == "agrees"


def test_a_claimed_range_whose_bound_the_zero_width_interval_sits_on_agrees(tmp_path):
    """The ends of a claimed range belong to it, so the interval [1, 1] lies in [0.9, 1]."""
    body = "g,a,b\n" + "".join(f"u{i},{i},{i}\n" for i in range(60))
    for claim_range, expect in (("[0.9, 1.0]", "agrees"), ("[-1.0, 1.0]", "agrees"), ("[0.9, 0.99]", "refuted")):
        proj = _project(
            tmp_path,
            body,
            f'[[relationships]]\nid = "R_bound"\nx = "d.a"\ny = "d.b"\n'
            f'kind = "correlation"\nmethod = "spearman"\n'
            f'claimed_range = {claim_range}\nresampling_unit = "g"\n',
        )
        assert _one(relate.check(proj))["verdict"] == expect, claim_range


# ---------------------------------------------------------------------------
# A refutation that rounding would hide
# ---------------------------------------------------------------------------


def _near_identity(tmp_path: Path, n: int = 200, swaps: int = 12) -> Path:
    """A column and a copy in which 12 pairs of neighbours have changed places, as when one calculation runs twice with
    tiny differences. The correlation is 1 - 1.8e-5, which reads as 1.000 with three decimals. Nearly every resampled
    table has such a pair, so the whole interval lies below 1."""
    xs = list(range(n))
    ys = list(range(n))
    for s in range(swaps):
        i = 10 + 10 * s
        ys[i], ys[i + 1] = ys[i + 1], ys[i]
    body = "g,a,b\n" + "".join(f"u{i},{x},{y}\n" for i, (x, y) in enumerate(zip(xs, ys, strict=True)))
    return _project(
        tmp_path,
        body,
        '[[relationships]]\nid = "A1_is_deterministic_KNOWN_ANSWER"\n'
        'x = "d.a"\ny = "d.b"\nkind = "correlation"\nmethod = "spearman"\n'
        'claimed = 1.0\nresampling_unit = "g"\n',
    )


def test_a_real_refutation_that_prints_as_one_point_zero_now_states_its_margin(tmp_path):
    r = _one(relate.check(_near_identity(tmp_path)))
    # Every number in this sentence reads as 1.000, and the claim is refuted.
    assert r["verdict"] == "refuted"
    assert "claimed 1.0 lies OUTSIDE the 95% CI [1.000, 1.000] for r = 1.000" in r["why"]
    assert r["estimate"] < 1.0 and r["ci_lo"] < 1.0
    # So the text goes on and says by how much.
    assert "printed numbers are rounded and this refutation is real" in r["why"]
    # A claim of exactly 1 may differ from the estimate by 1e-12. So the text compares the difference from the estimate
    # with that allowance, and not the difference from the interval.
    assert "|1 - r| = 1.8e-05" in r["why"] and "times that allowance" in r["why"]
    assert "1e-12" in r["why"]


def test_a_refutation_the_printed_line_already_shows_is_left_alone(tmp_path):
    """The added sentence is only for a difference that rounding hides."""
    body = "g,a,b\n" + "".join(f"u{i},{i},{(i * 7) % 61}\n" for i in range(60))
    proj = _project(
        tmp_path,
        body,
        '[[relationships]]\nid = "A2_does_not_reorder"\nx = "d.a"\ny = "d.b"\n'
        'kind = "correlation"\nmethod = "spearman"\nclaimed = 1.0\n'
        'resampling_unit = "g"\n',
    )
    r = _one(relate.check(proj))
    assert r["verdict"] == "refuted"
    assert "lies OUTSIDE" in r["why"]
    assert "printed numbers are rounded" not in r["why"]


def test_tie_tol_does_not_tie_a_pair_that_straddles_its_grid_boundary(tmp_path):
    """`tie_tol` rounds each value to a multiple of the tolerance, so two close values are equal only when they round
    to the same one. A larger tolerance makes a pair on two sides of a boundary rarer and never excludes it. Where two
    runs differ by noise, claim a range and not exactly 1."""
    tol = 1e-4
    # 1e-6 apart, on two sides of a boundary.
    straddling = relate._snap([1.000049999, 1.000050999], tol)
    assert straddling[0] != straddling[1]
    # 1e-6 apart, on the same side.
    inside = relate._snap([1.000020000, 1.000021000], tol)
    assert inside[0] == inside[1]


def test_the_claimed_range_that_replaces_a_known_answer_of_exactly_one_agrees(tmp_path):
    """Two runs that differ by noise do not correlate at exactly 1. A claimed range from 0.9999 to 1 leaves room for
    the noise."""
    ys = list(range(200))
    for s in range(12):  # the same 12 pairs as in `_near_identity`
        i = 10 + 10 * s
        ys[i], ys[i + 1] = ys[i + 1], ys[i]
    body = "g,a,b\n" + "".join(f"u{i},{i},{y}\n" for i, y in enumerate(ys))
    proj = _project(
        tmp_path,
        body,
        '[[relationships]]\nid = "KA1c_range"\nx = "d.a"\ny = "d.b"\n'
        'kind = "correlation"\nmethod = "spearman"\n'
        'claimed_range = [0.9999, 1.0]\nresampling_unit = "g"\n',
    )
    r = _one(relate.check(proj))
    assert r["verdict"] == "agrees" and r["ci_hi"] <= 1.0
    # A claim of exactly 1 is refuted on the same data.
    assert _one(relate.check(_near_identity(tmp_path)))["verdict"] == "refuted"
