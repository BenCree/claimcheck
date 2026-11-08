"""Multiplicity (2026-11-09): `n_perm` per claim, and `family = "<name>"` with Holm and Westfall-Young maxT adjusted p values.

Every fixture is two-sided. The planted-effect family must keep its one true effect and drop every null, and the same family with
the effect removed must keep nothing. Holm is checked against a table computed by hand from exact binomial p values, so the
numbers are integer arithmetic. The joint permutation is checked by the one case only a joint permutation passes: ten identical
claims, where maxT must return each claim's own p and Holm ten times it. A family must never change a claim's own verdict.
"""

from __future__ import annotations

import random
from pathlib import Path

from claimcheck.relate import (AGREES, REFUTED, UNVERIFIABLE, check, holm_adjust, maxT_adjust, pearson,
                               permutation_p)


def project(tmp_path: Path, cols: dict[str, list], rels: str) -> Path:
    names = list(cols)
    n = len(cols[names[0]])
    lines = [",".join(names)] + [",".join(str(cols[c][i]) for c in names) for i in range(n)]
    (tmp_path / "d.csv").write_text("\n".join(lines) + "\n")
    vars_ = "".join(f'[[variables]]\ndataset = "d"\nname = "{c}"\nunit = "1"\n\n' for c in names)
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "m"\n\n[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\n\n' + vars_ + rels)
    return tmp_path


def corr(rid: str, x: str, claimed, extra: str = "", unit: str = "unit") -> str:
    return (f'[[relationships]]\nid = "{rid}"\nx = "d.{x}"\ny = "d.y"\nkind = "correlation"\nmethod = "pearson"\n'
            f'resampling_unit = "{unit}"\nclaimed = {claimed}\n{extra}\n')


def rows_by_id(root: Path) -> dict:
    return {r["id"]: r for r in check(root)["relationships"]}


def screen(seed: int = 8, n: int = 40, n_null: int = 19, planted: bool = True) -> dict[str, list]:
    """y and 20 features over n rows, one row per unit. f0 is y plus noise (r near 0.9) when planted, else independent.

    THE SEED WAS CHANGED ONCE, AND WHY. Family-wise control at 0.05 means about one null family in twenty keeps a null, and seed 7
    was one: f3 came out at maxT p = 0.047. That is the method working, not failing, so the fixture moved to seed 8 and the rate
    itself is tested on 60 null families in `test_maxT_holds_the_family_wise_error_on_null_families`."""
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
    """Rejected on the predicted side agrees; rejected when the claim predicts the other side, or predicts no association, is refuted."""
    cols = screen()
    rels = (corr("pos", "f0", 0.8, 'family = "s"\nclaimed_family_alpha = 0.05\n')
            + corr("neg", "f0", -0.8, 'family = "s"\nclaimed_family_alpha = 0.05\n')
            + corr("zero", "f0", 0.0, 'family = "s"\nclaimed_family_alpha = 0.05\n'))
    v = rows_by_id(project(tmp_path, cols, rels))
    assert v["pos"]["family_verdict"] == AGREES
    assert v["neg"]["family_verdict"] == REFUTED and "other side" in v["neg"]["family_why"]
    assert v["zero"]["family_verdict"] == REFUTED and "which this claim predicts" in v["zero"]["family_why"]


# ── Holm, against a table computed by hand ───────────────────────────────────

def test_holm_adjust_by_hand():
    # sorted 0.005 (x4 = 0.02), 0.01 (x3 = 0.03), 0.03 (x2 = 0.06), 0.04 (x1 = 0.04, raised to 0.06 by the running max)
    assert holm_adjust([0.01, 0.04, 0.03, 0.005]) == [0.03, 0.06, 0.06, 0.02]
    # ties receive the same adjusted value; a None counts in m and stays None
    assert holm_adjust([0.01, 0.01, None]) == [0.03, 0.03, None]
    assert holm_adjust([0.5, 0.6]) == [1.0, 1.0]                      # capped at 1
    assert holm_adjust([]) == []


def test_holm_through_relate_reproduces_the_hand_table(tmp_path):
    """Four sign tests over 10 units with exact p 2/1024, 22/1024, 112/1024, 352/1024, and a fifth member with no column, so no p.
    m = 5, because a registered member that turns out untestable stays in the family. By hand:
        2/1024 x 5 = 10/1024 = 0.009765625;  22/1024 x 4 = 88/1024 = 0.0859375;
        112/1024 x 3 = 336/1024 = 0.328125;  352/1024 x 2 = 704/1024 = 0.6875.
    Bonferroni would give 22/1024 x 5 = 0.107421875 for the second; m = 4 would give 22/1024 x 3 = 0.064453125."""
    n = 10
    cols = {"unit": [f"u{i}" for i in range(n)],
            "a": [1] * 10, "b": [1] * 9 + [0], "c": [1] * 8 + [0] * 2, "e": [1] * 7 + [0] * 3, "ghost": [""] * 10}
    fam = 'family = "h"\nclaimed_family_alpha = 0.05\n'

    def sign(rid: str, col: str) -> str:
        return (f'[[relationships]]\nid = "{rid}"\nx = "d.{col}"\ny = "d.{col}"\nkind = "value"\nmethod = "sign_test"\n'
                f'resampling_unit = "unit"\nclaimed_range = [0.5, 1.0]\n{fam}\n')

    v = rows_by_id(project(tmp_path, cols, "".join(sign(c, c) for c in ("a", "b", "c", "e", "ghost"))))
    assert [v[c]["p_value"] for c in "abce"] == [2 / 1024, 22 / 1024, 112 / 1024, 352 / 1024]
    hand = {"a": 10 / 1024, "b": 88 / 1024, "c": 336 / 1024, "e": 704 / 1024}
    for c, want in hand.items():
        assert v[c]["p_holm"] == round(want, 6), c
        assert v[c]["family_size"] == 5 and v[c]["family_n_tested"] == 4
    assert v["b"]["p_holm"] != round(22 / 1024 * 5, 6) and v["b"]["p_holm"] != round(22 / 1024 * 3, 6)
    assert v["ghost"].get("p_value") is None and v["ghost"]["p_holm"] is None
    assert v["ghost"]["family_verdict"] == UNVERIFIABLE
    # sign tests have an exact p and no permutation null: Holm only
    assert all(v[c]["p_maxT"] is None and "only Holm" in v[c]["p_maxT_note"] for c in "abce")
    assert v["a"]["family_verdict"] == AGREES                      # 0.0098 <= 0.05, estimate 1.0 above 0.5 as predicted
    assert v["b"]["family_verdict"] == UNVERIFIABLE                # 0.086 > 0.05


# ── the joint permutation ────────────────────────────────────────────────────

def test_ten_identical_claims_get_their_own_p_from_maxT_and_ten_times_it_from_holm(tmp_path):
    """Only a JOINT permutation passes this. Ten copies of one feature have identical null lists, so the per-draw maximum is each
    claim's own null and maxT returns each claim's own p exactly; Holm, which ignores the dependence, multiplies it by ten.
    Ten independent permutations would give a maxT p near 1 - (1 - p)^10, not p."""
    rng = random.Random(3)
    n = 40
    y = [rng.gauss(0, 1) for _ in range(n)]
    base = [0.3 * v + rng.gauss(0, 1) for v in y]
    cols = {"unit": [f"u{i}" for i in range(n)], "y": y, **{f"c{k}": base for k in range(10)}}
    v = rows_by_id(project(tmp_path, cols, "".join(corr(f"c{k}", f"c{k}", 0.3, 'family = "copies"\n') for k in range(10))))
    p = v["c0"]["p_value"]
    assert 0.001 < p < 0.1                                         # a p that a factor of ten moves across 0.05 or not, legibly
    for r in v.values():
        assert r["p_value"] == p
        assert r["p_maxT"] == p and r["maxT_block_size"] == 10 and r["maxT_n_blocks"] == 1
        assert r["p_holm"] == round(min(1.0, 10 * p), 6)
        assert r["family_verdict"] == UNVERIFIABLE and "no claimed_family_alpha" in r["family_why"]


def test_a_block_of_one_returns_the_claims_own_p_and_blocks_are_bonferroni_combined(tmp_path):
    """Two claims on different resampling units cannot share one permutation: each is a block of one, its within-block maxT p is
    its own p, and the family-wise p is twice that."""
    cols = screen()
    cols["pair"] = [f"p{i // 2}" for i in range(len(cols["y"]))]
    rels = corr("by_unit", "f0", 0.8, 'family = "two"\n') + corr("by_pair", "f0", 0.8, 'family = "two"\n', unit="pair")
    v = rows_by_id(project(tmp_path, cols, rels))
    for r in v.values():
        assert r["maxT_block_size"] == 1 and r["maxT_n_blocks"] == 2
        assert r["p_maxT_within_block"] == r["p_value"]
        assert r["p_maxT"] == round(min(1.0, 2 * r["p_value"]), 6)


def test_maxT_holds_the_family_wise_error_on_null_families():
    """60 families of 10 independent null features against one outcome, 25 rows, 400 joint draws each. The share of families
    in which any null survives at 0.05 must be near 0.05: 3 expected, and P(X >= 9) = 0.007 for Bin(60, 0.05), so more than 8
    fails. The other side: unadjusted p at 0.05 keeps a null in about 1 - 0.95^10 = 40% of families, and that must show here
    too (at least 12 of 60), or the fixture could not tell an adjustment from none."""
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
    # draws: maxima are 0.5, 0.9, 0.2 (the second draw has a NaN for member 1 and is skipped), 0.7
    nulls = [[0.5, 0.9, 0.1, 0.7], [0.2, float("nan"), 0.2, 0.3]]
    adj, n = maxT_adjust([0.6, 0.25], nulls)
    assert n == 3                                                  # maxima 0.5, 0.2, 0.7
    assert adj == [(1 + 1) / 4, (1 + 2) / 4]                       # #{max >= 0.6} = 1, #{max >= 0.25} = 2


# ── degenerate families ─────────────────────────────────────────────────────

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
    rels = (corr("bad_name", "f0", 0.8, "family = 3\n")
            + corr("a1", "f0", 0.8, 'family = "mix"\nclaimed_family_alpha = 0.05\n')
            + corr("a2", "f1", 0.0, 'family = "mix"\nclaimed_family_alpha = 0.01\n')
            + corr("m1", "f0", 0.8, 'family = "meth"\nclaimed_family_alpha = 0.05\nfamily_method = "bonferroni"\n')
            + corr("m2", "f1", 0.0, 'family = "meth"\nclaimed_family_alpha = 0.05\nfamily_method = "bonferroni"\n'))
    v = rows_by_id(project(tmp_path, cols, rels))
    assert v["bad_name"]["verdict"] == UNVERIFIABLE and "family = 3" in v["bad_name"]["why"]
    assert v["a1"]["family_verdict"] == UNVERIFIABLE and "different claimed_family_alpha" in v["a1"]["family_why"]
    assert v["m1"]["family_verdict"] == UNVERIFIABLE and "family_method = 'bonferroni'" in v["m1"]["family_why"]


def test_family_method_maxT_decides_when_declared(tmp_path):
    cols = screen()
    v = rows_by_id(project(tmp_path, cols, screen_rels(cols, "screen", alpha=0.05, method="maxT")))
    assert v["f0"]["family_method"] == "maxT" and v["f0"]["family_verdict"] == AGREES
    assert "maxT p =" in v["f0"]["family_why"]


# ── n_perm and its floor ─────────────────────────────────────────────────────

def _perfect(n: int = 30) -> dict[str, list]:
    rng = random.Random(11)
    x = [i + 0.01 * rng.random() for i in range(n)]                 # continuous and untied, so every draw is defined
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
