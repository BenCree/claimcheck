"""Two-sided tests for claimcheck.validate: schema, methods, beliefs, and column headers.

Each test fails on the behaviour being guarded against, and the pair of fixtures per case differs
only in the thing under test, so none of them can pass by construction.

Run: /home/ben/miniforge3/envs/al_mace/bin/python -m pytest tests/test_validate.py -q
"""

import json

from claimcheck import validate as V


def _ctx(
    tmp_path,
    *,
    columns="edge_id,rho",
    unit="edge_id",
    x="pairs.rho",
    write_file=True,
    extra_dataset=False,
    n_rows=2,
):
    body = [
        "[project]",
        'name = "t"',
        "",
        "[[datasets]]",
        'id = "pairs"',
        'origin = "computed"',
        'level = "real"',
        'files = ["data/pairs.csv"]',
        "",
    ]
    if extra_dataset:
        body += [
            "[[datasets]]",
            'id = "other"',
            'origin = "computed"',
            'level = "real"',
            'files = ["data/other.csv"]',
            "",
        ]
        (tmp_path / "data").mkdir(exist_ok=True)
        (tmp_path / "data" / "other.csv").write_text("edge_id,z\na,1\n")
    # Physical units for every column, because `relate` refuses a claim on an undeclared quantity
    # before it ever looks at the resampling unit, and "unit" means both things in this codebase.
    for col in columns.split(","):
        body += [
            "[[variables]]",
            'dataset = "pairs"',
            f'name = "{col}"',
            'unit = "dimensionless"',
            "",
        ]
    body += [
        "[[relationships]]",
        'id = "C1"',
        f'x = "{x}"',
        f'y = "{x}"',
        'kind = "value"',
        'method = "mean"',
        "claimed = 1.0",
        f'resampling_unit = "{unit}"',
    ]
    (tmp_path / "context.toml").write_text("\n".join(body) + "\n")
    if write_file:
        (tmp_path / "data").mkdir(exist_ok=True)
        rows = "\n".join(
            ",".join(["a"] + ["1"] * (len(columns.split(",")) - 1)) for _ in range(n_rows)
        )
        (tmp_path / "data" / "pairs.csv").write_text(columns + "\n" + rows + "\n")
    return tmp_path


def test_a_sound_claim_passes(tmp_path):
    r = V.validate(_ctx(tmp_path))
    assert r["n_errors"] == 0 and r["n_pending"] == 0, r["problems"]


def test_a_missing_x_column_is_an_error(tmp_path):
    # The fixture sets x and y to the same reference, so a missing column is reported for each key.
    r = V.validate(_ctx(tmp_path, x="pairs.not_there"))
    assert r["n_errors"] == 2
    assert {p["key"] for p in r["problems"]} == {"x", "y"}
    assert all("not_there" in p["detail"] for p in r["problems"])


def test_a_resampling_unit_that_is_a_concept_and_not_a_column_is_an_error(tmp_path):
    """The original guard: CYS1 and CYS2 returned a null estimate because cysteine was no column."""
    r = V.validate(_ctx(tmp_path, unit="cysteine"))
    assert r["n_errors"] == 1
    assert r["problems"][0]["key"] == "resampling_unit"
    assert "cysteine" in r["problems"][0]["detail"]


def test_the_same_unit_spelled_as_the_real_column_passes(tmp_path):
    """The other side of the previous test: only the unit name differs between the two fixtures."""
    assert V.validate(_ctx(tmp_path, unit="edge_id"))["n_errors"] == 0


def test_the_real_rbfe_known_answer_shape_is_caught(tmp_path):
    """`case` against `case_id`, and `edge` against `edge_id`, which is what the corpus has."""
    r = V.validate(_ctx(tmp_path, columns="case_id,rho", unit="case", x="pairs.rho"))
    assert r["n_errors"] == 1
    assert "case_id" in r["problems"][0]["detail"], "a near miss should be suggested"


def test_a_dataset_that_is_not_declared_is_an_error(tmp_path):
    r = V.validate(_ctx(tmp_path, x="ghost.rho"))
    assert r["n_errors"] >= 1
    assert any("not declared" in p["detail"] for p in r["problems"])


def test_a_file_not_yet_written_is_pending_and_not_an_error(tmp_path):
    """Work not done is not a defect, and RULES.md says the two must not be reported alike."""
    r = V.validate(_ctx(tmp_path, write_file=False))
    assert r["n_errors"] == 0
    assert r["n_pending"] >= 1
    assert all(p["code"] == V.PENDING for p in r["problems"])


def test_a_bare_column_name_is_resolved_with_one_dataset_and_refused_with_two(tmp_path):
    assert V.validate(_ctx(tmp_path, x="rho"))["n_errors"] == 0
    r = V.validate(_ctx(tmp_path, x="rho", extra_dataset=True))
    assert r["n_errors"] >= 1
    assert any("ambiguous" in p["detail"] for p in r["problems"])


def test_a_unit_on_the_other_side_of_a_join_is_found(tmp_path):
    """A joined claim may carry its unit on either dataset, so checking only one is false alarm."""
    d = _ctx(tmp_path, columns="rho,other_col", unit="edge_id", extra_dataset=True)
    body = (d / "context.toml").read_text().replace(
        'x = "pairs.rho"\ny = "pairs.rho"', 'x = "pairs.rho"\ny = "other.z"'
    )
    (d / "context.toml").write_text(body)
    res = V.validate(d)
    assert res["n_errors"] == 0
    assert res["n_warnings"] >= 1


# ------------------------------------------------------------------ the baseline


def test_the_baseline_grandfathers_a_recorded_error_and_blocks_a_new_one(tmp_path):
    d = _ctx(tmp_path, unit="cysteine")
    r = V.validate(d)
    assert r["n_errors"] == 1
    base = V.baseline_from({str(d.resolve()): r})
    new, why = V.against_baseline(r, base)
    assert new == 0 and "baseline" in why, "a recorded error must not block"
    new, why = V.against_baseline(r, {})
    assert new == 1 and why.startswith("1 NEW"), "an unrecorded error must block"


def test_a_directory_that_grows_an_error_blocks_even_though_it_is_in_the_baseline(tmp_path):
    r = dict(root=str(tmp_path), n_errors=3)
    new, why = V.against_baseline(r, {str(tmp_path.resolve()): 2})
    assert new == 1 and "NEW" in why


def test_a_directory_that_fixes_an_error_does_not_block(tmp_path):
    r = dict(root=str(tmp_path), n_errors=0)
    assert V.against_baseline(r, {str(tmp_path.resolve()): 2}) == (0, "")


# ------------------------------------------------------------------ the command line


def test_check_exits_one_on_a_new_error_and_zero_when_sound(tmp_path, capsys):
    (tmp_path / "bad").mkdir()
    (tmp_path / "good").mkdir()
    bad = _ctx(tmp_path / "bad", unit="cysteine")
    assert V.main([str(bad), "--check"]) == 1
    good = _ctx(tmp_path / "good")
    assert V.main([str(good), "--check"]) == 0


def test_check_with_a_baseline_exits_zero_on_a_recorded_error(tmp_path):
    (tmp_path / "d").mkdir()
    d = _ctx(tmp_path / "d", unit="cysteine")
    bfile = tmp_path / "baseline.json"
    bfile.write_text(json.dumps({str(d.resolve()): 1}))
    assert V.main([str(d), "--check", "--baseline", str(bfile)]) == 0
    bfile.write_text(json.dumps({}))
    assert V.main([str(d), "--check", "--baseline", str(bfile)]) == 1


# ------------------------------------------------------------------ relate marks it, loudly


def test_relate_marks_a_specification_error_and_exits_non_zero(tmp_path):
    """The net underneath the pre-flight check, for a caller that bypasses the rule."""
    from claimcheck import relate as R

    d = _ctx(tmp_path, unit="cysteine")
    got = R.check(d)
    assert got["n_spec_errors"] == 1
    assert got["spec_errors"][0]["key"] == "resampling_unit"
    bad = [r for r in got["relationships"] if r.get("spec_error")]
    assert len(bad) == 1 and bad[0]["spec_error_key"] == "resampling_unit"
    assert bad[0]["verdict"] == "unverifiable", "the vocabulary is deliberately unchanged"
    assert R.main([str(d), str(tmp_path / "out.json")]) == 1, "a spec error must not exit zero"


def test_relate_exits_zero_and_flags_nothing_on_a_sound_claim(tmp_path):
    """The other side: only the resampling unit differs between this fixture and the one above."""
    from claimcheck import relate as R

    d = _ctx(tmp_path, unit="edge_id")
    got = R.check(d)
    assert got["n_spec_errors"] == 0 and got["spec_errors"] == []
    assert not any(r.get("spec_error") for r in got["relationships"])
    assert R.main([str(d), str(tmp_path / "out.json")]) == 0


def test_an_unknown_method_is_a_specification_error_too(tmp_path):
    """A method that does not exist is a mistake in the declaration, not a result about world."""
    from claimcheck import relate as R

    d = _ctx(tmp_path)
    (d / "context.toml").write_text(
        (d / "context.toml").read_text().replace('method = "mean"', 'method = "not_a_method"')
    )
    got = R.check(d)
    assert got["n_spec_errors"] == 1
    assert got["spec_errors"][0]["key"] == "method"


def test_the_sound_claims_are_still_adjudicated_beside_a_broken_one(tmp_path):
    """One unsound claim must not cost the verdicts of its neighbours (fail-soft rule)."""
    from claimcheck import relate as R

    d = _ctx(tmp_path, unit="edge_id")
    body = (d / "context.toml").read_text()
    body += (
        '\n[[relationships]]\nid = "C2"\nx = "pairs.rho"\ny = "pairs.rho"\n'
        'kind = "value"\nmethod = "mean"\nclaimed = 1.0\nresampling_unit = "cysteine"\n'
    )
    (d / "context.toml").write_text(body)
    got = R.check(d)
    assert got["n_spec_errors"] == 1
    ok = [r for r in got["relationships"] if not r.get("spec_error")]
    assert len(ok) == 1 and ok[0]["id"] == "C1"
    assert ok[0]["estimate"] is not None, "the sound claim still carries an estimate"


def test_a_directory_with_no_context_is_an_error_not_a_crash(tmp_path):
    r = V.validate(tmp_path / "nothing")
    assert r["n_errors"] == 1 and "no context.toml" in r["problems"][0]["detail"]


def test_an_unreadable_csv_is_reported_and_does_not_stop_the_sweep(tmp_path):
    d = _ctx(tmp_path)
    (d / "data" / "pairs.csv").write_bytes(b"\xff\xfe\x00bad")
    r = V.validate(d)
    assert r["n_errors"] >= 1
    assert all(p.get("category") == "unreadable" for p in r["problems"] if p["code"] == V.ERROR)
    assert any("unreadable" in p["detail"] for p in r["problems"])


def test_empty_join_is_unverifiable_and_not_a_spec_error(tmp_path):
    """A zero-overlap join between two valid datasets is unverifiable, not a spec error."""
    from claimcheck import relate as R

    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "a.csv").write_text("k,x,u\nk1,1.0,u1\nk2,2.0,u2\n")
    (tmp_path / "data" / "b.csv").write_text("k,y\nk3,3.0\nk4,4.0\n")
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "empty_join"\n\n'
        '[[datasets]]\nid = "a"\norigin = "computed"\nlevel = "real"\nfiles = ["data/a.csv"]\n\n'
        '[[datasets]]\nid = "b"\norigin = "computed"\nlevel = "real"\nfiles = ["data/b.csv"]\n\n'
        '[[variables]]\ndataset = "a"\nname = "x"\nunit = "1"\n\n'
        '[[variables]]\ndataset = "b"\nname = "y"\nunit = "1"\n\n'
        '[[relationships]]\nid = "R1"\nx = "a.x"\ny = "b.y"\njoin = "k"\n'
        'kind = "correlation"\nmethod = "spearman"\nclaimed = 0.5\nresampling_unit = "u"\n'
    )
    got = R.check(tmp_path)
    assert got["n_spec_errors"] == 0
    assert got["relationships"][0]["verdict"] == "unverifiable"
    assert R.main([str(tmp_path), str(tmp_path / "out.json")]) == 0


def test_y_resampling_unit_and_offset_are_checked_against_y_dataset(tmp_path):
    """For stratified_dF, y_resampling_unit and offset must live in y's dataset, not x's."""
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "frames.csv").write_text("rep,well,only_in_x\n1,0,0.0\n")
    (tmp_path / "data" / "deltas.csv").write_text("inc,delta\n1,0.5\n")
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "strat"\n\n'
        '[[datasets]]\nid = "frames"\norigin = "computed"\nlevel = "real"\n'
        'files = ["data/frames.csv"]\n\n'
        '[[datasets]]\nid = "deltas"\norigin = "computed"\nlevel = "real"\n'
        'files = ["data/deltas.csv"]\n\n'
        '[[relationships]]\nid = "S1"\nx = "frames.well"\ny = "deltas.delta"\n'
        'kind = "value"\nmethod = "stratified_dF"\nclaimed = 0.0\nkT = 0.59\n'
        'resampling_unit = "rep"\ny_resampling_unit = "only_in_x"\noffset = "only_in_x"\n'
    )
    r = V.validate(tmp_path)
    keys = {p["key"] for p in r["problems"] if p["code"] == V.ERROR}
    assert keys == {"y_resampling_unit", "offset"}


# ------------------------------------------------------------------ schema & method checks


def test_toml_syntax_error_returns_structured_error_instead_of_crashing(tmp_path):
    (tmp_path / "context.toml").write_text('[project]\nname = "unterminated\n')
    r = V.validate(tmp_path)
    assert r["n_errors"] == 1
    assert r["problems"][0]["category"] == "toml_syntax"

    (tmp_path / "context.toml").write_text('[project]\nname = "closed"\n')
    assert V.validate(tmp_path)["n_errors"] == 0


def test_project_table_and_conflicting_license_validation(tmp_path):
    (tmp_path / "context.toml").write_text('datasets = []\n')
    assert V.validate(tmp_path)["n_errors"] == 1

    (tmp_path / "context.toml").write_text('[project]\nname = "   "\n')
    assert V.validate(tmp_path)["n_errors"] == 1

    (tmp_path / "context.toml").write_text(
        '[project]\nname = "p"\nlicense = "MIT"\nlicence = "Apache-2.0"\n'
    )
    r_conf = V.validate(tmp_path)
    assert r_conf["n_errors"] == 1 and r_conf["problems"][0]["key"] == "project.license"

    (tmp_path / "context.toml").write_text('[project]\nname = "p"\nlicense = "MIT"\n')
    assert V.validate(tmp_path)["n_errors"] == 0


def test_dataset_schema_and_header_only_csv_validation(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "empty_rows.csv").write_text("session,face\n")

    # Header with 0 data rows is caught before relate crashes with DatasetError.
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "p"\n\n'
        '[[datasets]]\nid = "d1"\norigin = "computed"\nfiles = ["data/empty_rows.csv"]\n'
    )
    r_empty = V.validate(tmp_path)
    assert r_empty["n_errors"] == 1
    assert "has a header and no rows" in r_empty["problems"][0]["detail"]

    # Adding 1 data row makes the dataset pass.
    (tmp_path / "data" / "empty_rows.csv").write_text("session,face\nS1,4\n")
    assert V.validate(tmp_path)["n_errors"] == 0

    # Manual dataset without source/retrieved/sha256 fails; with them passes.
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "p"\n\n'
        '[[datasets]]\nid = "m1"\norigin = "manual"\nfiles = ["data/empty_rows.csv"]\n'
    )
    r_man = V.validate(tmp_path)
    assert r_man["n_errors"] == 1 and "source" in r_man["problems"][0]["detail"]

    (tmp_path / "context.toml").write_text(
        '[project]\nname = "p"\n\n'
        '[[datasets]]\nid = "m1"\norigin = "manual"\nfiles = ["data/empty_rows.csv"]\n'
        'source = "lab"\nretrieved = 2026-12-01\nsha256 = "abc"\n'
    )
    assert V.validate(tmp_path)["n_errors"] == 0


def test_duplicate_ids_and_method_kind_mismatch_are_errors(tmp_path):
    d = _ctx(tmp_path)
    base_txt = (d / "context.toml").read_text()

    # Duplicate relationship id -> ERROR (prevents BeliefError crash).
    dup = base_txt + (
        '\n[[relationships]]\nid = "C1"\nx = "pairs.rho"\ny = "pairs.rho"\n'
        'kind = "value"\nmethod = "mean"\nclaimed = 1.0\nresampling_unit = "edge_id"\n'
    )
    r_dup = V.validate(d, context_text=dup)
    assert r_dup["n_errors"] == 1 and r_dup["problems"][0]["category"] == "duplicate_id"

    # Unknown method -> ERROR listing valid methods.
    bad_m = base_txt.replace('method = "mean"', 'method = "t_test"')
    r_m = V.validate(d, context_text=bad_m)
    assert r_m["n_errors"] == 1 and "pearson" in r_m["problems"][0]["detail"]

    # Kind mismatch -> ERROR stating expected kind.
    bad_k = base_txt.replace('kind = "value"', 'kind = "correlation"')
    r_k = V.validate(d, context_text=bad_k)
    assert r_k["n_errors"] == 1 and "value" in r_k["problems"][0]["detail"]


def test_claimed_and_claimed_range_bounds_validation(tmp_path):
    d = _ctx(tmp_path)
    base_txt = (d / "context.toml").read_text()

    # Quoted "inf" in claimed_range is caught with explicit TOML float instruction.
    str_inf = base_txt.replace("claimed = 1.0", 'claimed_range = [0.0, "inf"]')
    r_inf = V.validate(d, context_text=str_inf)
    assert r_inf["n_errors"] == 1 and "without quotes" in r_inf["problems"][0]["detail"]

    # Bare TOML inf passes.
    bare_inf = base_txt.replace("claimed = 1.0", "claimed_range = [0.0, inf]")
    assert V.validate(d, context_text=bare_inf)["n_errors"] == 0

    # Reversed range lo > hi fails.
    rev = base_txt.replace("claimed = 1.0", "claimed_range = [5.0, 2.0]")
    assert V.validate(d, context_text=rev)["n_errors"] == 1

    # Boolean claimed = true fails.
    bool_cl = base_txt.replace("claimed = 1.0", "claimed = true")
    assert V.validate(d, context_text=bool_cl)["n_errors"] == 1


def test_method_specific_constraints_two_sided(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "d.csv").write_text("u,label,s1,s2\nu1,1,0.9,0.2\nu2,0,0.1,0.8\n")
    header = (
        '[project]\nname = "m"\n\n'
        '[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["data/d.csv"]\n\n'
        '[[variables]]\ndataset = "d"\nname = "label"\nunit = "1"\n\n'
        '[[variables]]\ndataset = "d"\nname = "s1"\nunit = "1"\n\n'
        '[[variables]]\ndataset = "d"\nname = "s2"\nunit = "1"\n\n'
    )

    # bedroc requires alpha > 0.
    bad_bedroc = header + (
        '[[relationships]]\nid = "B"\nx = "d.label"\ny = "d.s1"\n'
        'kind = "correlation"\nmethod = "bedroc"\nclaimed = 0.5\n'
    )
    assert V.validate(tmp_path, context_text=bad_bedroc)["n_errors"] == 1
    assert V.validate(tmp_path, context_text=bad_bedroc + "alpha = 20.0\n")["n_errors"] == 0

    # roc_auc_difference requires baseline in same dataset and x != y.
    bad_rad = header + (
        '[[relationships]]\nid = "R"\nx = "d.label"\ny = "d.s1"\n'
        'kind = "correlation"\nmethod = "roc_auc_difference"\nclaimed = 0.0\n'
    )
    assert V.validate(tmp_path, context_text=bad_rad)["n_errors"] == 1
    ok_rad = bad_rad + 'baseline = "d.s2"\n'
    assert V.validate(tmp_path, context_text=ok_rad)["n_errors"] == 0

    # pool_check requires group == resampling_unit, x == y, claimed in (None, 1, 1.0).
    bad_pc = header + (
        '[[relationships]]\nid = "P"\nx = "d.s1"\ny = "d.s1"\n'
        'kind = "value"\nmethod = "pool_check"\ngroup = "u"\nclaimed = 0\n'
    )
    assert V.validate(tmp_path, context_text=bad_pc)["n_errors"] == 1
    ok_pc = bad_pc.replace("claimed = 0", "claimed = 1")
    assert V.validate(tmp_path, context_text=ok_pc)["n_errors"] == 0

    # binomial_count checks x == y and p_null strictly in (0, 1); forbids p_null elsewhere.
    bad_bc = header + (
        '[[relationships]]\nid = "BC"\nx = "d.label"\ny = "d.label"\n'
        'kind = "value"\nmethod = "binomial_count"\nclaimed = 0.5\np_null = 1.0\n'
    )
    assert V.validate(tmp_path, context_text=bad_bc)["n_errors"] == 1
    ok_bc = bad_bc.replace("p_null = 1.0", "p_null = 0.25")
    assert V.validate(tmp_path, context_text=ok_bc)["n_errors"] == 0


def test_belief_validation_catches_bad_tested_by_and_passes_valid_belief(tmp_path):
    d = _ctx(tmp_path)
    base_txt = (d / "context.toml").read_text()

    bad_belief = base_txt + (
        '\n[[belief.nodes]]\nid = "n1"\nkind = "method"\n\n'
        '[[belief.nodes]]\nid = "n2"\nkind = "reference"\n\n'
        '[[belief.claims]]\nsubject = "n1"\npredicate = "approximates"\n'
        'object = "n2"\ntested_by = "NO_SUCH_CLAIM"\n'
    )
    r_bad = V.validate(d, context_text=bad_belief)
    assert r_bad["n_errors"] == 1
    assert r_bad["problems"][0]["category"] == "belief_schema"

    ok_belief = bad_belief.replace("NO_SUCH_CLAIM", "C1")
    assert V.validate(d, context_text=ok_belief)["n_errors"] == 0


def test_paired_metric_differences_validate_baseline_and_tie_tol(tmp_path):
    """spearman_difference, pearson_difference and mae_difference accept same-dataset baseline and reject missing/cross-dataset."""
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "d.csv").write_text("u,x,y,b\nu1,1.0,1.1,2.0\nu2,2.0,2.1,1.0\n")
    (tmp_path / "data" / "other.csv").write_text("u,b\nu1,2.0\nu2,1.0\n")
    header = (
        '[project]\nname = "pmd"\n\n'
        '[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["data/d.csv"]\n\n'
        '[[datasets]]\nid = "other"\norigin = "computed"\nfiles = ["data/other.csv"]\n\n'
        '[[variables]]\ndataset = "d"\nname = "x"\nunit = "kcal/mol"\n\n'
        '[[variables]]\ndataset = "d"\nname = "y"\nunit = "kcal/mol"\n\n'
        '[[variables]]\ndataset = "d"\nname = "b"\nunit = "kcal/mol"\n\n'
    )

    for method in ("spearman_difference", "pearson_difference", "mae_difference"):
        valid = header + (
            f'[[relationships]]\nid = "C_{method}"\nx = "d.x"\ny = "d.y"\n'
            f'baseline = "d.b"\nkind = "correlation"\nmethod = "{method}"\n'
            f'claimed = 0.0\nresampling_unit = "u"\n'
        )
        res_ok = V.validate(tmp_path, context_text=valid)
        assert res_ok["n_errors"] == 0, (method, res_ok["problems"])

        missing_base = header + (
            f'[[relationships]]\nid = "C_{method}"\nx = "d.x"\ny = "d.y"\n'
            f'kind = "correlation"\nmethod = "{method}"\n'
            f'claimed = 0.0\nresampling_unit = "u"\n'
        )
        res_miss = V.validate(tmp_path, context_text=missing_base)
        assert res_miss["n_errors"] == 1
        assert res_miss["problems"][0]["key"] == "baseline"

        cross_base = valid.replace('baseline = "d.b"', 'baseline = "other.b"')
        res_cross = V.validate(tmp_path, context_text=cross_base)
        assert res_cross["n_errors"] == 1
        assert res_cross["problems"][0]["key"] == "baseline"
        assert "same dataset" in res_cross["problems"][0]["detail"]

    # tie_tol is valid on spearman_difference, rejected on pearson_difference and mae_difference.
    sp_tt = header + (
        '[[relationships]]\nid = "SP_TT"\nx = "d.x"\ny = "d.y"\n'
        'baseline = "d.b"\nkind = "correlation"\nmethod = "spearman_difference"\n'
        'claimed = 0.0\nresampling_unit = "u"\ntie_tol = 1e-6\n'
    )
    assert V.validate(tmp_path, context_text=sp_tt)["n_errors"] == 0
    for bad_m in ("pearson_difference", "mae_difference"):
        res_tt = V.validate(tmp_path, context_text=sp_tt.replace("spearman_difference", bad_m))
        assert res_tt["n_errors"] == 1 and res_tt["problems"][0]["key"] == "tie_tol"
