"""A result can differ from chance and still lie on the wrong side of it, which is what these tests are about.

An AUC of 0.2 is far from the 0.5 of pure chance and does not support a claim of 0.8. A family is a group of claims
that are tested together, and its verdict has to know what chance gives for each method.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from claimcheck.relate import AGREES, REFUTED, UNVERIFIABLE, check

N, ACTIVE, PLACES = 42, 14, 14


def table() -> dict[str, list]:
    """42 compounds, 14 of them active. `good` ranks the actives high, and `bad` is the opposite. `in_good` and
    `in_bad` mark the first 14 of each ranking, and `most` and `few` are yes for most compounds and for few."""
    rng = random.Random(12)
    label = [1] * ACTIVE + [0] * (N - ACTIVE)
    good = [round(2.2 * a + rng.gauss(0, 1), 5) for a in label]

    def top(score: list[float]) -> list[int]:
        cut = sorted(score, reverse=True)[PLACES - 1]
        return [int(v >= cut) for v in score]

    bad = [-v for v in good]
    return {
        "id": [f"c{i}" for i in range(N)],
        "label": label,
        "good": good,
        "bad": bad,
        "in_good": top(good),
        "in_bad": top(bad),
        "noise": [round(rng.gauss(0, 1), 5) for _ in label],
        "most": [int(i % 10 != 0) for i in range(N)],
        "few": [int(i % 10 == 0) for i in range(N)],
    }


def family(tmp_path: Path, *claims: str) -> list[dict]:
    """The results of the given claims, declared as one family at the level 0.05. Each claim is TOML text, as `claim`
    writes it."""
    cols = table()
    names = list(cols)
    (tmp_path / "d.csv").write_text(
        "\n".join([",".join(names)] + [",".join(str(cols[c][i]) for c in names) for i in range(N)]) + "\n"
    )
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "f"\n\n[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\n\n'
        + "".join(f'[[variables]]\ndataset = "d"\nname = "{c}"\nunit = "1"\n\n' for c in names)
        + "".join(
            f'[[relationships]]\nid = "C{i}"\nfamily = "F"\nclaimed_family_alpha = 0.05\nresampling_unit = "id"\n{c}\n'
            for i, c in enumerate(claims)
        )
    )
    return check(tmp_path)["relationships"]


def claim(method: str, y: str, rest: str) -> str:
    kind = "correlation" if method in ("roc_auc", "bedroc") else "value"
    x = "label" if method != "binomial_count" else y
    return f'x = "d.{x}"\ny = "d.{y}"\nkind = "{kind}"\nmethod = "{method}"\n{rest}'


#: For each method: a column above chance, a column below it, a claim of more than chance, and a claim of less.
CASES = [
    ("roc_auc", "good", "bad", "claimed = 0.9", "claimed = 0.1"),
    ("bedroc", "good", "bad", "alpha = 5.0\nclaimed = 0.9", "alpha = 5.0\nclaimed = 0.01"),
    ("topn_recovery", "in_good", "in_bad", "claimed = 0.8", "claimed = 0.05"),
    ("binomial_count", "most", "few", "claimed_range = [0.6, 1.0]", "claimed_range = [0.0, 0.4]"),
]


@pytest.mark.parametrize("method, high, low, claim_high, claim_low", CASES, ids=[c[0] for c in CASES])
def test_a_rejected_null_agrees_only_on_the_side_that_was_claimed(tmp_path, method, high, low, claim_high, claim_low):
    rows = family(
        tmp_path,
        claim(method, high, claim_high),
        claim(method, low, claim_high),
        claim(method, high, claim_low),
        claim(method, low, claim_low),
    )
    # Every result differs from chance, so the side alone decides.
    assert all(r["p_holm"] <= 0.05 for r in rows), [r["p_holm"] for r in rows]
    assert [r["family_verdict"] for r in rows] == [AGREES, REFUTED, REFUTED, AGREES], [r["family_why"] for r in rows]
    # The verdict on the claim alone, which does not know what chance gives, says the same.
    assert rows[1]["verdict"] == rows[2]["verdict"] == REFUTED
    assert "the other side of" in rows[1]["family_why"] and f"{rows[1]['null_value']:g}" in rows[1]["family_why"]


def test_each_row_carries_the_null_its_p_was_computed_against(tmp_path):
    """Chance is 0.5 for an AUC and 0 for a correlation. For a shortlist it is the share of all compounds on it, for
    BEDROC it depends on `alpha` and the share of actives, and for a count the claim may name it."""
    rows = family(
        tmp_path,
        claim("roc_auc", "good", "claimed = 0.9"),
        claim("bedroc", "good", "alpha = 5.0\nclaimed = 0.9"),
        claim("topn_recovery", "in_good", "claimed = 0.8"),
        claim("binomial_count", "most", "claimed_range = [0.6, 1.0]\np_null = 0.75"),
        claim("roc_auc", "good", "claimed = 0.9").replace("roc_auc", "pearson"),
    )
    auc, bed, top, count, r = (x["null_value"] for x in rows)
    assert auc == 0.5 and r == 0.0 and count == 0.75
    assert top == PLACES / N and rows[2]["p_null"] == 0.333333  # the exact value and the printed one
    assert bed != rows[1]["random_expectation"] and round(bed, 6) == rows[1]["random_expectation"]


def test_a_claim_of_the_null_itself_is_refuted_when_the_null_is_rejected(tmp_path):
    """Each of these claims gives the value of chance itself. 0.333333 stands for 1/3, as the result prints it, and not
    for a value a little below."""
    expected = family(tmp_path, claim("bedroc", "good", "alpha = 5.0\nclaimed = 0.9"))[0]["random_expectation"]
    rows = family(
        tmp_path,
        claim("roc_auc", "good", "claimed = 0.5"),
        claim("bedroc", "bad", f"alpha = 5.0\nclaimed = {expected}"),
        claim("topn_recovery", "in_bad", "claimed = 0.333333"),
        claim("binomial_count", "few", "claimed = 0.5"),
    )
    assert [r["family_verdict"] for r in rows] == [REFUTED] * 4, [r["family_why"] for r in rows]
    assert all("which this claim predicts, is rejected" in r["family_why"] for r in rows)


def test_a_null_that_is_not_rejected_and_a_claim_without_a_side_stay_open(tmp_path):
    """The first claim is about noise, which does not differ from chance. The second range has 0.5 inside, so it does
    not say on which side. The third begins at the value of chance, and that does name a side."""
    rows = family(
        tmp_path,
        claim("roc_auc", "noise", "claimed = 0.9"),
        claim("roc_auc", "good", "claimed_range = [0.4, 1.0]"),
        claim("topn_recovery", "in_good", "claimed_range = [0.333333, 1.0]"),
    )
    assert rows[0]["family_verdict"] == UNVERIFIABLE and "not rejected" in rows[0]["family_why"]
    assert rows[1]["family_verdict"] == UNVERIFIABLE and "does not predict a side of 0.5" in rows[1]["family_why"]
    assert rows[2]["family_verdict"] == AGREES, rows[2]["family_why"]


def test_a_sign_test_and_a_correlation_are_read_as_before(tmp_path):
    """Chance is 0.5 for a sign test and 0 for a correlation."""
    rows = family(
        tmp_path,
        'x = "d.most"\ny = "d.most"\nkind = "value"\nmethod = "sign_test"\nclaimed_range = [0.5, 1.0]',
        'x = "d.few"\ny = "d.few"\nkind = "value"\nmethod = "sign_test"\nclaimed_range = [0.5, 1.0]',
        'x = "d.label"\ny = "d.good"\nkind = "correlation"\nmethod = "pearson"\nclaimed = 0.7',
        'x = "d.label"\ny = "d.bad"\nkind = "correlation"\nmethod = "pearson"\nclaimed = 0.7',
    )
    assert [r["family_verdict"] for r in rows] == [AGREES, REFUTED, AGREES, REFUTED]
    assert [r["null_value"] for r in rows] == [0.5, 0.5, 0.0, 0.0]
