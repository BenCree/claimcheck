"""Tests of F1, one number for how well a shortlist matches the actives.

F1 is high only if most of the shortlist is active (precision) and most of the actives are on it (recall). A claim
names the shortlist as `x` and the actives as `y`, both as columns of yes and no.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from claimcheck.relate import AGREES, REFUTED, UNVERIFIABLE, _f1, check

VARS = (
    '[[variables]]\ndataset = "d"\nname = "unit"\nunit = "1"\n\n'
    '[[variables]]\ndataset = "d"\nname = "predicted"\nunit = "1"\n\n'
    '[[variables]]\ndataset = "d"\nname = "truth"\nunit = "1"\n'
)


# ---------------------------------------------------------------------------
# F1 alone, on cases that can be worked out by hand
# ---------------------------------------------------------------------------


def test_perfect_prediction_is_one():
    """A shortlist of exactly the actives scores 1."""
    assert _f1([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0


def test_inverted_prediction_is_zero():
    """A shortlist of exactly the inactives scores 0, because it has no true positive."""
    assert _f1([0, 0, 1, 1], [1, 1, 0, 0]) == 0.0


def test_hand_computed_case():
    """2 true positives (TP), 1 false positive (FP) and 1 false negative (FN) give 2*2 / (2*2 + 1 + 1) = 4/6."""
    predicted = [1, 1, 1, 0, 0]
    truth = [1, 1, 0, 1, 0]
    assert _f1(predicted, truth) == pytest.approx(4.0 / 6.0)


def test_it_is_the_same_both_ways_round():
    """When the shortlist and the actives change places, false positives become false negatives. F1 counts both
    alike."""
    predicted = [1, 0, 0, 0]
    truth = [1, 1, 1, 0]
    forward = _f1(predicted, truth)  # TP 1, FP 0, FN 2 -> 2/4
    backward = _f1(truth, predicted)  # TP 1, FP 2, FN 0 -> 2/4
    assert forward == pytest.approx(0.5)
    assert backward == pytest.approx(0.5)
    # Two on the shortlist and one active, and the other way round.
    assert _f1([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(2.0 / 3.0)
    assert _f1([1, 0, 0, 0], [1, 1, 0, 0]) == pytest.approx(2.0 / 3.0)
    # Four on the shortlist and one active, and the other way round.
    assert _f1([1] * 4, [1, 0, 0, 0]) == pytest.approx(2.0 / 5.0)
    assert _f1([1, 0, 0, 0], [1] * 4) == pytest.approx(2.0 / 5.0)


def test_booleans_and_indicators_behave_identically():
    """Values of 0.5 and above count as yes, as they do for the method `fraction`. So a column of 0 and 1 and a column
    of probabilities can give the same answer."""
    assert _f1([1.0, 0.0], [1.0, 0.0]) == _f1([0.9, 0.1], [0.75, 0.25])


def test_no_positive_anywhere_is_undefined_not_zero():
    """Without any active and with an empty shortlist there is nothing to measure. A 0 would look like a bad shortlist
    and a 1 like a perfect one, so `_f1` gives no value."""
    assert _f1([0, 0, 0], [0, 0, 0]) is None


def test_mismatched_lengths_and_empty_return_none():
    assert _f1([], []) is None
    assert _f1([1, 0], [1]) is None


# ---------------------------------------------------------------------------
# F1 as a claim, with its interval and its verdict
# ---------------------------------------------------------------------------


def project(
    tmp_path: Path,
    rels: str,
    n: int = 400,
    recall: float = 0.9,
    precision: float = 0.9,
    base_rate: float = 0.25,
    seed: int = 5,
) -> Path:
    """Made-up compounds, a share of `base_rate` active. Each active is on the shortlist with the probability `recall`.
    The number of false positives gives the wanted `precision` as long as that is the same as `recall`, as in every
    test here."""
    rng = random.Random(seed)
    lines = ["unit,predicted,truth"]
    for i in range(n):
        truth = 1 if rng.random() < base_rate else 0
        if truth:
            predicted = 1 if rng.random() < recall else 0
        else:
            predicted = 1 if rng.random() < (1.0 - precision) * base_rate / (1 - base_rate) else 0
        lines.append(f"{i},{predicted},{truth}")
    (tmp_path / "d.csv").write_text("\n".join(lines) + "\n")
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "f1"\n\n[[datasets]]\nid = "d"\norigin = "computed"\n'
        'files = ["d.csv"]\n\n' + VARS + "\n" + rels
    )
    return tmp_path


def rel(rid: str, claimed=None, rng=None) -> str:
    s = (
        f'[[relationships]]\nid = "{rid}"\nx = "d.predicted"\ny = "d.truth"\n'
        'kind = "value"\nmethod = "f1"\nresampling_unit = "unit"\n'
    )
    if claimed is not None:
        s += f"claimed = {claimed}\n"
    if rng is not None:
        s += "claimed_range = [" + ", ".join(str(v) for v in rng) + "]\n"
    return s + "\n"


def verdicts(tmp_path: Path, rels: str, **kw) -> dict:
    return {r["id"]: r for r in check(project(tmp_path, rels, **kw))["relationships"]}


def test_a_good_retriever_agrees_with_a_high_range(tmp_path):
    v = verdicts(tmp_path, rel("good", rng=[0.6, 1.0]), recall=0.9, precision=0.9)["good"]
    assert v["verdict"] == AGREES
    assert v["estimate"] > 0.6
    assert v["ci_lo"] <= v["estimate"] <= v["ci_hi"]


def test_the_same_retriever_is_refuted_by_a_low_range(tmp_path):
    """The same data with a claim that is too low, because the verdict has to depend on the claim as well."""
    v = verdicts(tmp_path, rel("good", rng=[0.0, 0.3]), recall=0.9, precision=0.9)["good"]
    assert v["verdict"] == REFUTED


def test_a_useless_retriever_is_refuted_by_a_high_range(tmp_path):
    v = verdicts(tmp_path, rel("poor", rng=[0.6, 1.0]), recall=0.05, precision=0.05)["poor"]
    assert v["verdict"] == REFUTED


def test_a_wide_range_is_unverifiable_not_confirmed(tmp_path):
    """With 40 compounds the interval is wide and reaches over the lower end of the claimed range, so the claim is not
    confirmed."""
    v = verdicts(tmp_path, rel("mid", rng=[0.5, 1.0]), n=40, recall=0.5, precision=0.5)["mid"]
    assert v["verdict"] == UNVERIFIABLE


def test_value_claims_carry_no_p_or_r_squared(tmp_path):
    """F1 comes with an interval and no p value, and R squared is for correlations only."""
    v = verdicts(tmp_path, rel("good", rng=[0.6, 1.0]))["good"]
    # The key is there without a value.
    assert v["p_value"] is None
    assert v.get("r_squared") is None


def test_an_empty_prediction_reports_unverifiable(tmp_path):
    """Without any active and with an empty shortlist the claim cannot be checked. That is not the same as a score of
    zero."""
    (tmp_path / "d.csv").write_text("unit,predicted,truth\n" + "\n".join(f"{i},0,0" for i in range(50)) + "\n")
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "f1"\n\n[[datasets]]\nid = "d"\norigin = "computed"\n'
        'files = ["d.csv"]\n\n' + VARS + "\n" + rel("empty", rng=[0.0, 1.0])
    )
    out = {r["id"]: r for r in check(tmp_path)["relationships"]}["empty"]
    assert out["verdict"] == UNVERIFIABLE


def test_f1_is_registered_as_a_value_method():
    from claimcheck.relate import ESTIMATORS

    assert "f1" in ESTIMATORS
    assert ESTIMATORS["f1"][1] == "value"
    assert "precision" in ESTIMATORS
    assert ESTIMATORS["precision"][1] == "value"
    assert "recall" in ESTIMATORS
    assert ESTIMATORS["recall"][1] == "value"


def test_f1_precision_recall_emit_confusion_matrix_counts(tmp_path):
    """Each of the three methods also gives the four counts behind its value, and the shares that follow from them."""
    rows = [
        # 6 true positives: on the shortlist and active
        *(("u" + str(i), 1, 1) for i in range(6)),
        # 2 false positives: on the shortlist and inactive
        *(("u" + str(6 + i), 1, 0) for i in range(2)),
        # 3 false negatives: active and not on the shortlist
        *(("u" + str(8 + i), 0, 1) for i in range(3)),
        # 9 true negatives
        *(("u" + str(11 + i), 0, 0) for i in range(9)),
    ]
    (tmp_path / "d.csv").write_text("unit,predicted,truth\n" + "\n".join(f"{u},{p},{t}" for u, p, t in rows) + "\n")
    rels = (
        '[[relationships]]\nid = "c_f1"\nx = "d.predicted"\ny = "d.truth"\n'
        'kind = "value"\nmethod = "f1"\nresampling_unit = "unit"\nclaimed_range = [0.2, 0.99]\n\n'
        '[[relationships]]\nid = "c_prec"\nx = "d.predicted"\ny = "d.truth"\n'
        'kind = "value"\nmethod = "precision"\nresampling_unit = "unit"\nclaimed_range = [0.2, 1.0]\n\n'
        '[[relationships]]\nid = "c_prec_bad"\nx = "d.predicted"\ny = "d.truth"\n'
        'kind = "value"\nmethod = "precision"\nresampling_unit = "unit"\nclaimed_range = [0.0, 0.2]\n\n'
        '[[relationships]]\nid = "c_rec"\nx = "d.predicted"\ny = "d.truth"\n'
        'kind = "value"\nmethod = "recall"\nresampling_unit = "unit"\nclaimed_range = [0.2, 1.0]\n\n'
        '[[relationships]]\nid = "c_rec_bad"\nx = "d.predicted"\ny = "d.truth"\n'
        'kind = "value"\nmethod = "recall"\nresampling_unit = "unit"\nclaimed_range = [0.0, 0.1]\n'
    )
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "f1_cm"\n\n[[datasets]]\nid = "d"\norigin = "computed"\n'
        'files = ["d.csv"]\n\n' + VARS + "\n" + rels
    )
    out = {r["id"]: r for r in check(tmp_path)["relationships"]}
    for cid in ("c_f1", "c_prec", "c_rec"):
        row = out[cid]
        assert row["tp"] == 6
        assert row["fp"] == 2
        assert row["fn"] == 3
        assert row["tn"] == 9
        assert row["precision"] == pytest.approx(6.0 / 8.0)
        assert row["recall"] == pytest.approx(6.0 / 9.0)
        assert row["specificity"] == pytest.approx(9.0 / 11.0)
        assert row["fpr"] == pytest.approx(2.0 / 11.0)
        assert row["verdict"] == AGREES
    assert out["c_f1"]["estimate"] == pytest.approx(12.0 / 17.0)
    assert out["c_prec"]["estimate"] == pytest.approx(6.0 / 8.0)
    assert out["c_rec"]["estimate"] == pytest.approx(6.0 / 9.0)
    assert out["c_prec_bad"]["verdict"] == REFUTED
    assert out["c_rec_bad"]["verdict"] == REFUTED
