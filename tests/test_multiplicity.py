"""Many claims at once: `family = "<name>"` gives p values that allow for the number of claims.

Of twenty claims about noise, one is expected to look significant at 0.05. There are two remedies. Holm's
method works for any p values. The maxT method of Westfall and Young shuffles the data once for all
claims, so it knows when claims say much the same. A real effect among columns of noise has to survive
both, and when it is taken out nothing may. A family never changes the verdict of a claim itself. The number
of shuffles, `n_perm`, is tested here too.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from claimcheck.relate import AGREES, REFUTED, UNVERIFIABLE, check, holm_adjust, maxT_adjust, pearson, permutation_p
from claimcheck.validate import validate


def project(tmp_path: Path, cols: dict[str, list], rels: str) -> Path:
    names = list(cols)
    n = len(cols[names[0]])
    lines = [",".join(names)] + [",".join(str(cols[c][i]) for c in names) for i in range(n)]
    (tmp_path / "d.csv").write_text("\n".join(lines) + "\n")
    vars_ = "".join(f'[[variables]]\ndataset = "d"\nname = "{c}"\nunit = "1"\n\n' for c in names)
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "m"\n\n[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\n\n' + vars_ + rels
    )
    return tmp_path


def corr(rid: str, x: str, claimed, extra: str = "", unit: str = "unit") -> str:
    return (
        f'[[relationships]]\nid = "{rid}"\nx = "d.{x}"\ny = "d.y"\nkind = "correlation"\nmethod = "pearson"\n'
        f'resampling_unit = "{unit}"\nclaimed = {claimed}\n{extra}\n'
    )


def rows_by_id(root: Path) -> dict:
    return {r["id"]: r for r in check(root)["relationships"]}


def screen(seed: int = 8, n: int = 40, n_null: int = 19, planted: bool = True) -> dict[str, list]:
    """An outcome `y` and 20 features. If `planted`, f0 is y plus noise (r near 0.9). The others are noise.

    At 0.05 about one family of noise in twenty keeps a claim by chance. With seed 8 this one does not, but
    another seed may, and that would be no mistake in the method. How often it happens is tested in
    `test_maxT_holds_the_family_wise_error_on_null_families`.
    """
    rng = random.Random(seed)
    y = [rng.gauss(0, 1) for _ in range(n)]
    cols: dict[str, list] = {"unit": [f"u{i}" for i in range(n)], "y": y}
    cols["f0"] = [v + 0.5 * rng.gauss(0, 1) for v in y] if planted else [rng.gauss(0, 1) for _ in range(n)]
    for k in range(1, n_null + 1):
        cols[f"f{k}"] = [rng.gauss(0, 1) for _ in range(n)]
    return cols


def screen_rels(cols: dict, family: str | None, alpha: float | None = None, method: str | None = None) -> str:
    extra = ""
    if family:
        extra += f'family = "{family}"\n'
    if alpha is not None:
        extra += f"claimed_family_alpha = {alpha}\n"
    if method is not None:
        extra += f'family_method = "{method}"\n'
    feats = [c for c in cols if c.startswith("f")]
    return "".join(corr(f, f, 0.8 if f == "f0" else 0.0, extra) for f in feats)


# ── one planted effect among many nulls ──────────────────────────────────────


def test_the_planted_effect_survives_and_the_nulls_do_not(tmp_path):
    cols = screen()
    v = rows_by_id(project(tmp_path, cols, screen_rels(cols, "screen", alpha=0.05)))
    assert all(r["family_size"] == 20 and r["family_n_tested"] == 20 for r in v.values())
    assert all(r["maxT_n_blocks"] == 1 and r["maxT_block_size"] == 20 for r in v.values())
    assert v["f0"]["p_holm"] <= 0.05 and v["f0"]["p_maxT"] <= 0.05
    assert v["f0"]["family_verdict"] == AGREES
    for k in range(1, 20):
        r = v[f"f{k}"]
        assert r["p_holm"] > 0.05 and r["p_maxT"] > 0.05, r["id"]
        assert r["family_verdict"] == UNVERIFIABLE and "not rejected" in r["family_why"]


def test_with_the_effect_removed_nothing_survives(tmp_path):
    cols = screen(planted=False)
    v = rows_by_id(project(tmp_path, cols, screen_rels(cols, "screen", alpha=0.05)))
    assert all(r["p_holm"] > 0.05 and r["p_maxT"] > 0.05 for r in v.values())
    assert all(r["family_verdict"] == UNVERIFIABLE for r in v.values())
    assert check(tmp_path)["families"]["screen"]["n_null_rejected"] == 0


def test_the_family_verdict_reads_the_predicted_side(tmp_path):
    """An effect that is found agrees with a claim that predicts this side. A claim that predicts the other
    side, or no effect at all, is refuted."""
    cols = screen()
    rels = (
        corr("pos", "f0", 0.8, 'family = "s"\nclaimed_family_alpha = 0.05\n')
        + corr("neg", "f0", -0.8, 'family = "s"\nclaimed_family_alpha = 0.05\n')
        + corr("zero", "f0", 0.0, 'family = "s"\nclaimed_family_alpha = 0.05\n')
    )
    v = rows_by_id(project(tmp_path, cols, rels))
    assert v["pos"]["family_verdict"] == AGREES
    assert v["neg"]["family_verdict"] == REFUTED and "other side" in v["neg"]["family_why"]
    assert v["zero"]["family_verdict"] == REFUTED and "which this claim predicts" in v["zero"]["family_why"]


# ── Holm, against a table worked out by hand ─────────────────────────────────


def test_holm_adjust_by_hand():
    # From the smallest on: 0.005 x 4 = 0.02, 0.01 x 3 = 0.03, 0.03 x 2 = 0.06 and 0.04 x 1 = 0.04. The last
    # one becomes 0.06, because no adjusted p may be smaller than the one before it.
    assert holm_adjust([0.01, 0.04, 0.03, 0.005]) == [0.03, 0.06, 0.06, 0.02]
    # Equal p values get the same answer. A claim without a p still counts, so 0.01 is multiplied by 3.
    assert holm_adjust([0.01, 0.01, None]) == [0.03, 0.03, None]
    assert holm_adjust([0.5, 0.6]) == [1.0, 1.0]  # capped at 1
    assert holm_adjust([]) == []


def test_holm_through_relate_reproduces_the_hand_table(tmp_path):
    """Four sign tests over 10 units, and a fifth claim on an empty column, which has no p.

    The exact p values are 2, 22, 112 and 352 of 1024. The fifth claim counts in the family all the same:
        2/1024 x 5 = 10/1024 = 0.009765625;  22/1024 x 4 = 88/1024 = 0.0859375;
        112/1024 x 3 = 336/1024 = 0.328125;  352/1024 x 2 = 704/1024 = 0.6875.
    Bonferroni's method would multiply the second one by 5, and a family of four would multiply it by 3.
    """
    n = 10
    cols = {
        "unit": [f"u{i}" for i in range(n)],
        "a": [1] * 10,
        "b": [1] * 9 + [0],
        "c": [1] * 8 + [0] * 2,
        "e": [1] * 7 + [0] * 3,
        "ghost": [""] * 10,
    }
    fam = 'family = "h"\nclaimed_family_alpha = 0.05\n'

    def sign(rid: str, col: str) -> str:
        return (
            f'[[relationships]]\nid = "{rid}"\nx = "d.{col}"\ny = "d.{col}"\nkind = "value"\nmethod = "sign_test"\n'
            f'resampling_unit = "unit"\nclaimed_range = [0.5, 1.0]\n{fam}\n'
        )

    v = rows_by_id(project(tmp_path, cols, "".join(sign(c, c) for c in ("a", "b", "c", "e", "ghost"))))
    assert [v[c]["p_value"] for c in "abce"] == [2 / 1024, 22 / 1024, 112 / 1024, 352 / 1024]
    hand = {"a": 10 / 1024, "b": 88 / 1024, "c": 336 / 1024, "e": 704 / 1024}
    for c, want in hand.items():
        assert v[c]["p_holm"] == round(want, 6), c
        assert v[c]["family_size"] == 5 and v[c]["family_n_tested"] == 4
    assert v["b"]["p_holm"] != round(22 / 1024 * 5, 6) and v["b"]["p_holm"] != round(22 / 1024 * 3, 6)
    assert v["ghost"].get("p_value") is None and v["ghost"]["p_holm"] is None
    assert v["ghost"]["family_verdict"] == UNVERIFIABLE
    # A sign test has an exact p and shuffles nothing, so only Holm's method can be used.
    assert all(v[c]["p_maxT"] is None and "only Holm" in v[c]["p_maxT_note"] for c in "abce")
    assert v["a"]["family_verdict"] == AGREES  # 0.0098 <= 0.05, estimate 1.0 above 0.5 as predicted
    assert v["b"]["family_verdict"] == UNVERIFIABLE  # 0.086 > 0.05


# ── maxT, which shuffles once for all claims ─────────────────────────────────


def test_ten_identical_claims_get_their_own_p_from_maxT_and_ten_times_it_from_holm(tmp_path):
    """Ten copies of one feature. If all claims see the same shuffles, the largest value of a shuffle is
    the value of every copy, and maxT gives each its own p. Holm does not see that they are copies, and
    multiplies the p by ten. If each claim were shuffled for itself, maxT would give about 1 - (1 - p)^10."""
    rng = random.Random(3)
    n = 40
    y = [rng.gauss(0, 1) for _ in range(n)]
    base = [0.3 * v + rng.gauss(0, 1) for v in y]
    cols = {"unit": [f"u{i}" for i in range(n)], "y": y, **{f"c{k}": base for k in range(10)}}
    v = rows_by_id(
        project(tmp_path, cols, "".join(corr(f"c{k}", f"c{k}", 0.3, 'family = "copies"\n') for k in range(10)))
    )
    p = v["c0"]["p_value"]
    assert 0.001 < p < 0.1  # small enough that ten times as much can be told from it
    for r in v.values():
        assert r["p_value"] == p
        assert r["p_maxT"] == p and r["maxT_block_size"] == 10 and r["maxT_n_blocks"] == 1
        assert r["p_holm"] == round(min(1.0, 10 * p), 6)
        assert r["family_verdict"] == UNVERIFIABLE and "no claimed_family_alpha" in r["family_why"]


def test_a_block_of_one_returns_the_claims_own_p_and_blocks_are_bonferroni_combined(tmp_path):
    """Two claims with different resampling units cannot share their shuffles, so each is a block of its
    own. Within a block of one the p stays as it is, and for two blocks it is multiplied by two."""
    cols = screen()
    cols["pair"] = [f"p{i // 2}" for i in range(len(cols["y"]))]
    rels = corr("by_unit", "f0", 0.8, 'family = "two"\n') + corr("by_pair", "f0", 0.8, 'family = "two"\n', unit="pair")
    v = rows_by_id(project(tmp_path, cols, rels))
    for r in v.values():
        assert r["maxT_block_size"] == 1 and r["maxT_n_blocks"] == 2
        assert r["p_maxT_within_block"] == r["p_value"]
        assert r["p_maxT"] == round(min(1.0, 2 * r["p_value"]), 6)


def test_maxT_holds_the_family_wise_error_on_null_families():
    """60 families of ten claims about noise. At 0.05 a claim should survive in about 3 of them, and 9 or
    more would happen by chance 3 times in 1000. Without an adjustment it would be 1 - 0.95^10 = 40% of
    the families. That has to show here too, or this test could not tell an adjustment from none."""
    adjusted = raw = 0
    for fam in range(60):
        rng = random.Random(1000 + fam)
        n = 25
        y = [rng.gauss(0, 1) for _ in range(n)]
        nulls, obs, ps = [], [], []
        for _ in range(10):
            x = [rng.gauss(0, 1) for _ in range(n)]
            pairs = list(zip(x, y, strict=True))
            null: list[float] = []
            p, _floor = permutation_p(pairs, None, estimate=pearson, n_perm=400, null_out=null)
            nulls.append(null)
            obs.append(abs(pearson(x, y)))
            ps.append(p)
        adj, n_counted = maxT_adjust(obs, nulls)
        assert n_counted == 400
        adjusted += any(a <= 0.05 for a in adj)
        raw += any(p <= 0.05 for p in ps)
    assert adjusted <= 8, adjusted
    assert raw >= 12, raw


def test_maxT_adjust_by_hand():
    # Four shuffles of two claims. In the second one a claim has no value, so that shuffle is left out.
    nulls = [[0.5, 0.9, 0.1, 0.7], [0.2, float("nan"), 0.2, 0.3]]
    adj, n = maxT_adjust([0.6, 0.25], nulls)
    assert n == 3
    # The largest values of the others are 0.5, 0.2 and 0.7. One of them reaches 0.6, and two reach 0.25.
    # The real data count as one more shuffle.
    assert adj == [(1 + 1) / 4, (1 + 2) / 4]


# ── families of one claim, without a p, or with a mistake ───────────────────


def test_a_family_of_one_is_unverifiable(tmp_path):
    cols = screen()
    v = rows_by_id(project(tmp_path, cols, corr("solo", "f0", 0.8, 'family = "one"\nclaimed_family_alpha = 0.05\n')))
    r = v["solo"]
    assert r["family_size"] == 1 and r["p_holm"] == r["p_value"] and r["p_maxT"] == r["p_value"]
    assert r["family_verdict"] == UNVERIFIABLE and "one member" in r["family_why"]


def test_a_family_with_no_p_anywhere_is_unverifiable(tmp_path):
    n = 12
    cols = {"unit": [f"u{i}" for i in range(n)], "y": [""] * n, "f0": [""] * n, "f1": [""] * n}
    fam = 'family = "empty"\nclaimed_family_alpha = 0.05\n'
    v = rows_by_id(project(tmp_path, cols, corr("f0", "f0", 0.5, fam) + corr("f1", "f1", 0.5, fam)))
    for r in v.values():
        assert r["verdict"] == UNVERIFIABLE and r.get("p_value") is None
        assert r["p_holm"] is None and r["p_maxT"] is None
        assert r["family_verdict"] == UNVERIFIABLE and "no member" in r["family_why"]
    assert check(tmp_path)["families"]["empty"]["n_tested"] == 0


def test_malformed_family_keys_are_refused(tmp_path):
    cols = screen()
    rels = (
        corr("bad_name", "f0", 0.8, "family = 3\n")
        + corr("a1", "f0", 0.8, 'family = "mix"\nclaimed_family_alpha = 0.05\n')
        + corr("a2", "f1", 0.0, 'family = "mix"\nclaimed_family_alpha = 0.01\n')
        + corr("m1", "f0", 0.8, 'family = "meth"\nclaimed_family_alpha = 0.05\nfamily_method = "bonferroni"\n')
        + corr("m2", "f1", 0.0, 'family = "meth"\nclaimed_family_alpha = 0.05\nfamily_method = "bonferroni"\n')
    )
    v = rows_by_id(project(tmp_path, cols, rels))
    assert v["bad_name"]["verdict"] == UNVERIFIABLE and "family = 3" in v["bad_name"]["why"]
    assert v["a1"]["family_verdict"] == UNVERIFIABLE and "different claimed_family_alpha" in v["a1"]["family_why"]
    assert v["m1"]["family_verdict"] == UNVERIFIABLE and "family_method = 'bonferroni'" in v["m1"]["family_why"]


@pytest.mark.parametrize("wrong", ["claimed_family_alpha = [0.05]", 'family_method = ["holm"]'])
def test_a_list_in_a_family_key_is_said_in_the_family_verdict(tmp_path, wrong):
    cols = screen(n_null=1)
    root = project(
        tmp_path, cols, corr("A", "f0", 0.9, f'family = "f"\n{wrong}\n') + corr("B", "f1", 0, 'family = "f"')
    )
    a = rows_by_id(root)["A"]
    assert a["family_verdict"] == UNVERIFIABLE and wrong.split(" = ")[0] in a["family_why"]
    warned = [p for p in validate(root)["problems"] if p["key"] == "family"]
    assert [p["claim"] for p in warned] == ["A"] and warned[0]["code"] == "warning"


def test_a_claimed_range_that_is_a_table_names_no_side(tmp_path):
    """The null of its family is rejected, so the family verdict asks which side the claim predicts."""
    family = 'family = "f"\nclaimed_family_alpha = 0.05\n'
    wrong = corr("A", "f0", 0.9, family).replace("claimed = 0.9", "claimed_range = {lo = 0.5, hi = 1.0}")
    a = rows_by_id(project(tmp_path, screen(n_null=1), wrong + corr("B", "f1", 0, family)))["A"]
    assert a["family_verdict"] == UNVERIFIABLE and "does not predict a side" in a["family_why"]


def test_family_method_maxT_decides_when_declared(tmp_path):
    cols = screen()
    v = rows_by_id(project(tmp_path, cols, screen_rels(cols, "screen", alpha=0.05, method="maxT")))
    assert v["f0"]["family_method"] == "maxT" and v["f0"]["family_verdict"] == AGREES
    assert "maxT p =" in v["f0"]["family_why"]


# ── n_perm, and the smallest p that it allows ────────────────────────────────


def _perfect(n: int = 30) -> dict[str, list]:
    rng = random.Random(11)
    x = [i + 0.01 * rng.random() for i in range(n)]  # no two are equal, so no shuffle gives this r again
    return {"unit": [f"u{i}" for i in range(n)], "y": [v + 0.001 * rng.random() for v in x], "x": x}


def test_the_p_floor_is_one_over_n_perm_plus_one(tmp_path):
    for n_perm in (99, 999):
        (tmp_path / str(n_perm)).mkdir()
        r = rows_by_id(project(tmp_path / str(n_perm), _perfect(), corr("c", "x", 1.0, f"n_perm = {n_perm}\n")))["c"]
        assert r["p_floor"] == round(1 / (n_perm + 1), 6)
        assert r["p_value"] == r["p_floor"] and r["p_at_floor"]
        assert f"{n_perm} draws" in r["p_method"] and r["n_perm"] == n_perm
    (tmp_path / "default").mkdir()
    r = rows_by_id(project(tmp_path / "default", _perfect(), corr("c", "x", 1.0)))["c"]
    assert r["p_floor"] == round(1 / 2001, 6) and "2000 draws" in r["p_method"] and "n_perm" not in r


def test_a_malformed_n_perm_is_refused(tmp_path):
    rels = "".join(corr(f"c{i}", "x", 1.0, f"n_perm = {bad}\n") for i, bad in enumerate(("0", "-5", "2.5", "true")))
    v = rows_by_id(project(tmp_path, _perfect(), rels))
    for r in v.values():
        assert r["verdict"] == UNVERIFIABLE and "n_perm" in r["why"]


# ── a family changes no claim's verdict, and nothing outside a family changes ─


def test_declaring_a_family_changes_no_existing_field(tmp_path):
    cols = screen()
    (tmp_path / "plain").mkdir()
    (tmp_path / "fam").mkdir()
    plain = check(project(tmp_path / "plain", cols, screen_rels(cols, None)))
    fam = check(project(tmp_path / "fam", cols, screen_rels(cols, "screen", alpha=0.05)))
    assert "families" not in plain and "families" in fam
    for a, b in zip(plain["relationships"], fam["relationships"], strict=True):
        assert not any(k.startswith(("family", "p_holm", "p_maxT", "maxT", "claimed_family")) for k in a)
        for k, val in a.items():
            assert b[k] == val, k
    for key in ("verdicts", "levels", "any_refuted", "any_unverifiable"):
        assert plain[key] == fam[key]
    for d in (plain, fam):
        assert not any(k.startswith("_") for r in d["relationships"] for k in r)
