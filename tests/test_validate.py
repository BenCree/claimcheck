"""`claimcheck.validate` finds mistakes in `context.toml` before anything is computed.

A claim on a column that does not exist gets `unverifiable` from `relate`, and that looks the same as a
claim which the data cannot decide. Here it is an error that says what is wrong. Many tests come in
pairs that differ in one thing only.
"""

import contextlib
import io
import json

import pytest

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
    """A project with one claim on a mean. Each argument changes one thing about it."""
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
    # Every column gets a unit of measurement. Without one `relate` refuses the claim before it looks at
    # the resampling unit, which is a different thing: what counts as independent.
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
        rows = "\n".join(",".join(["a"] + ["1"] * (len(columns.split(",")) - 1)) for _ in range(n_rows))
        (tmp_path / "data" / "pairs.csv").write_text(columns + "\n" + rows + "\n")
    return tmp_path


def test_a_sound_claim_passes(tmp_path):
    r = V.validate(_ctx(tmp_path))
    assert r["n_errors"] == 0 and r["n_pending"] == 0, r["problems"]


def test_a_missing_x_column_is_an_error(tmp_path):
    # x and y name the same column, so it is reported twice.
    r = V.validate(_ctx(tmp_path, x="pairs.not_there"))
    assert r["n_errors"] == 2
    assert {p["key"] for p in r["problems"]} == {"x", "y"}
    assert all("not_there" in p["detail"] for p in r["problems"])


def test_a_resampling_unit_that_is_a_concept_and_not_a_column_is_an_error(tmp_path):
    """The cysteines may well be the independent units, but no column has that name."""
    r = V.validate(_ctx(tmp_path, unit="cysteine"))
    assert r["n_errors"] == 1
    assert r["problems"][0]["key"] == "resampling_unit"
    assert "cysteine" in r["problems"][0]["detail"]


def test_the_same_unit_spelled_as_the_real_column_passes(tmp_path):
    assert V.validate(_ctx(tmp_path, unit="edge_id"))["n_errors"] == 0


def test_the_real_rbfe_known_answer_shape_is_caught(tmp_path):
    """The claim says `case` and the column is called `case_id`. The error names the right one."""
    r = V.validate(_ctx(tmp_path, columns="case_id,rho", unit="case", x="pairs.rho"))
    assert r["n_errors"] == 1
    assert "case_id" in r["problems"][0]["detail"], "a near miss should be suggested"


def test_a_misspelt_column_gets_the_right_name_and_no_advice_to_declare_it(tmp_path):
    """The fourth letter is wrong, so it is not enough to compare how the names start."""
    r = V.validate(_ctx(tmp_path, columns="edge_id,cheap_score", x="pairs.cheep_score"))
    assert r["n_errors"] == 2 and r["n_warnings"] == 0
    assert all(p["detail"].endswith("Did you mean 'cheap_score'?") for p in r["problems"])


def test_where_no_name_is_close_the_first_ten_columns_are_listed(tmp_path):
    columns = ",".join(["edge_id", *(f"value_{i:02d}" for i in range(12))])
    detail = V.validate(_ctx(tmp_path, columns=columns, x="pairs.nosuch"))["problems"][0]["detail"]
    assert detail.endswith("The columns there are: " + ", ".join(columns.split(",")[:10]) + " and 3 more")


def test_a_missing_unit_is_reported_once_and_only_for_a_column_of_a_claim(tmp_path):
    d = _ctx(tmp_path, columns="edge_id,rho,label")
    ctx = d / "context.toml"
    ctx.write_text(ctx.read_text().replace('unit = "dimensionless"\n', ""))
    r = V.validate(d)
    assert [(p["claim"], p["key"], p["name"]) for p in r["problems"]] == [("C1", "x", "rho")]


def test_a_dataset_that_is_not_declared_is_an_error(tmp_path):
    r = V.validate(_ctx(tmp_path, x="ghost.rho"))
    assert r["n_errors"] >= 1
    assert any("not declared" in p["detail"] for p in r["problems"])


def test_a_file_not_yet_written_is_pending_and_not_an_error(tmp_path):
    """A table that the workflow has not made yet is work to do and no mistake. It is said once, and not again for
    each column of each claim."""
    r = V.validate(_ctx(tmp_path, write_file=False))
    assert r["n_errors"] == 0
    assert [(p["code"], p["claim"], p["name"]) for p in r["problems"]] == [(V.PENDING, "pairs", "data/pairs.csv")]


def test_a_bare_column_name_is_resolved_with_one_dataset_and_refused_with_two(tmp_path):
    assert V.validate(_ctx(tmp_path, x="rho"))["n_errors"] == 0
    r = V.validate(_ctx(tmp_path, x="rho", extra_dataset=True))
    assert r["n_errors"] >= 1
    assert any("ambiguous" in p["detail"] for p in r["problems"])


def test_a_unit_on_the_other_side_of_a_join_is_found(tmp_path):
    """A claim over two tables may have its resampling unit in either of them."""
    d = _ctx(tmp_path, columns="rho,other_col", unit="edge_id", extra_dataset=True)
    body = (
        (d / "context.toml").read_text().replace('x = "pairs.rho"\ny = "pairs.rho"', 'x = "pairs.rho"\ny = "other.z"')
    )
    (d / "context.toml").write_text(body)
    res = V.validate(d)
    assert res["n_errors"] == 0
    assert res["n_warnings"] >= 1
    # Before the workflow has made that table, it may still turn out to have the column. Once it is there without it,
    # the name is wrong.
    other = d / "data" / "other.csv"
    other.unlink()
    res = V.validate(d)
    assert (res["n_errors"], res["n_pending"]) == (0, 1), res["problems"]
    other.write_text("name,z\na,1\n")
    assert [p["key"] for p in V.validate(d)["problems"] if p["code"] == V.ERROR] == ["resampling_unit"]


# ------------------------------------------------------------------ the baseline
#
# A baseline is a list of the errors that are there already. They do not stop anything, new ones do.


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


def test_a_baseline_counts_for_a_whole_tree_too(tmp_path, capsys):
    _ctx(tmp_path, unit="cysteine")
    args = ["--tree", str(tmp_path), "--check", "--baseline", str(tmp_path / "baseline.json")]
    assert V.main(args) == 1
    assert V.main(["--tree", str(tmp_path), "--write-baseline", args[-1]]) == 0
    assert V.main(args) == 0
    said = capsys.readouterr().out
    assert "1 of them are not in the baseline" in said and "0 of them are not in the baseline" in said


def test_a_damaged_baseline_is_named_in_one_line(tmp_path, capsys):
    (tmp_path / "b.json").write_text("{bad")
    assert V.main([str(_ctx(tmp_path)), "--check", "--baseline", str(tmp_path / "b.json")]) == 2
    assert capsys.readouterr().err.startswith(f"error: {tmp_path / 'b.json'} is not valid JSON")


def test_the_report_goes_where_the_output_goes_when_it_is_called(tmp_path):
    with contextlib.redirect_stdout(io.StringIO()) as said:
        V.report(V.validate(_ctx(tmp_path)))
    assert said.getvalue().startswith("0 error(s)")


# ------------------------------------------------------------------ `relate` marks such mistakes too


def test_relate_exits_zero_and_flags_nothing_on_a_sound_claim(tmp_path):
    from claimcheck import relate as R

    d = _ctx(tmp_path, unit="edge_id")
    got = R.check(d)
    assert got["n_spec_errors"] == 0 and got["spec_errors"] == []
    assert not any(r.get("spec_error") for r in got["relationships"])
    assert R.main([str(d), str(tmp_path / "out.json")]) == 0


@pytest.mark.parametrize(
    "key, wrong",
    [
        ("method", {"method": "pearsom"}),
        ("kind", {"kind": "corelation"}),
        ("dataset", {"y": "f.b"}),
        ("join", {"y": "e.b"}),
        ("join", {"y": "e.b", "join": "v"}),
        ("x_or_y", {"y": "d.bb"}),
        ("resampling_unit", {"resampling_unit": "v"}),
        ("claimed", {"claimed": "0.9"}),
        ("claimed_range", {"claimed": None, "claimed_range": [0.9, 0.1]}),
        ("claimed_range", {"claimed_range": [0.8, 1.0]}),
        ("max_ci_width", {"max_ci_width": -1}),
        ("tie_tol", {"tie_tol": 0.1}),
        ("n_perm", {"n_perm": 0}),
        ("family", {"family": 3}),
        ("alpha", {"method": "bedroc"}),
        ("baseline", {"baseline": "d.a"}),
        ("x_or_y", {"method": "roc_auc_difference", "baseline": "d."}),
        ("baseline", {"method": "roc_auc_difference"}),
        ("baseline", {"method": "roc_auc_difference", "baseline": "e.a"}),
        ("x_or_y", {"method": "roc_auc_difference", "baseline": "d.b", "y": "d.a"}),
        ("event", {"kind": "value", "method": "sign_test", "event": "lower"}),
        ("x_or_y", {"kind": "value", "method": "binomial_count"}),
        ("p_null", {"kind": "value", "method": "binomial_count", "y": "d.a", "p_null": 2}),
        ("x_or_y", {"kind": "value", "method": "topn_recovery", "y": "d.a"}),
        ("group", {"kind": "value", "method": "pooled_sd", "y": "d.a"}),
        ("resampling_unit", {"kind": "value", "method": "pooled_sd", "y": "d.a", "group": "b"}),
        (
            "resampling_unit",
            {"resampling_unit": None, "kind": "value", "method": "pooled_sd", "y": "d.a", "group": "b"},
        ),
        ("x_or_y", {"kind": "value", "method": "pooled_sd", "group": "u"}),
        ("interval", {"kind": "value", "method": "pooled_sd", "y": "d.a", "group": "u", "interval": "boot"}),
        ("replicate_mean", {"kind": "value", "method": "pooled_se", "y": "d.a", "group": "u", "replicate_mean": "x"}),
        ("claimed", {"kind": "value", "method": "pool_check", "y": "d.a", "group": "u", "claimed": 0}),
        ("kT", {"kind": "value", "method": "stratified_dF", "y": "e.b"}),
        ("x_or_y", {"kind": "value", "method": "stratified_dF", "kT": 0.6}),
    ],
)
def test_a_mistake_in_a_claim_is_no_answer_of_the_data(tmp_path, key, wrong):
    """`relate` names the key and ends with an error, and `validate` has found the mistake before."""
    from claimcheck import relate as R

    context = '[project]\nname = "t"\n'
    for table in "de":
        (tmp_path / f"{table}.csv").write_text("u,a,b\n" + "".join(f"u{i // 2},{i},{i % 5}\n" for i in range(20)))
        context += f'[[datasets]]\nid = "{table}"\norigin = "computed"\nfiles = ["{table}.csv"]\n'
        context += 'resampling_unit = "u"\n'
        context += "".join(f'[[variables]]\ndataset = "{table}"\nname = "{c}"\nunit = "1"\n' for c in "ab")
    claim = {"id": "C", "x": "d.a", "y": "d.b", "kind": "correlation", "method": "pearson", "claimed": 0.9}
    claim |= {"resampling_unit": "u"} | wrong
    context += "[[relationships]]\n" + "".join(f"{k} = {json.dumps(v)}\n" for k, v in claim.items() if v is not None)
    (tmp_path / "context.toml").write_text(context)
    assert R.main([str(tmp_path), str(tmp_path / "claims.json")]) == 1
    report = json.loads((tmp_path / "claims.json").read_text())
    assert [(e["id"], e["key"]) for e in report["spec_errors"]] == [("C", key)]
    assert report["relationships"][0]["verdict"] == "unverifiable" and "estimate" not in report["relationships"][0]
    found = V.validate(tmp_path)
    assert found["n_errors"] or (wrong == {"y": "e.b"} and found["n_warnings"]), "without a `join` it only warns"


def test_the_sound_claims_are_still_adjudicated_beside_a_broken_one(tmp_path):
    """One broken claim must not cost the others their verdicts."""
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
    """Two good tables without a single key in common are no mistake in the declaration."""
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


def test_the_join_column_has_to_be_in_both_tables(tmp_path):
    d = _ctx(tmp_path, columns="edge_id,rho", extra_dataset=True)
    sound = (d / "context.toml").read_text().replace('y = "pairs.rho"', 'y = "other.z"') + 'join = "edge_id"\n'
    for join, wrong in (("edge_id", 0), ("rho", 1), ("nokey", 2)):
        text = sound.replace('join = "edge_id"', f'join = "{join}"')
        found = [p["key"] for p in V.validate(d, context_text=text)["problems"] if p["code"] == V.ERROR]
        assert found == ["join"] * wrong, join


def test_the_unit_of_a_dataset_is_looked_up_like_that_of_a_claim(tmp_path):
    d = _ctx(tmp_path)
    text = (d / "context.toml").read_text().replace('\nresampling_unit = "edge_id"', "")
    # A pooled claim names its unit in `group` too, and a blank one is none.
    pooled = text.replace('method = "mean"', 'method = "pooled_sd"\ngroup = "edge_id"')
    for claim, unit, wrong in ((text, "edge_id", []), (text, "ghost", ["resampling_unit"]), (pooled, "", [])):
        with_unit = claim.replace('origin = "computed"', f'origin = "computed"\nresampling_unit = "{unit}"')
        assert [p["key"] for p in V.validate(d, context_text=with_unit)["problems"]] == wrong


def test_what_relate_would_stop_at_is_an_error_here(tmp_path):
    text = (_ctx(tmp_path) / "context.toml").read_text() + 'evidence = "from the paper"\n'
    text = text.replace(
        'origin = "computed"', 'origin = "manual"\nsource = "a paper"\nretrieved = 2026-01-02\nsha256 = "00"'
    ).replace('files = ["data/pairs.csv"]', 'files = ["data/pairs.csv", "data/pairs2.csv"]')
    found = [p["key"] for p in V.validate(tmp_path, context_text=text)["problems"] if p["code"] == V.ERROR]
    assert found == ["datasets.files", "evidence"]


def test_a_claim_on_a_dataset_that_is_not_declared_says_nothing_about_its_unit(tmp_path):
    text = (_ctx(tmp_path) / "context.toml").read_text().replace("pairs.rho", "nods.rho")
    assert {p["key"] for p in V.validate(tmp_path, context_text=text)["problems"]} == {"x", "y"}


def test_each_unit_of_stratified_dF_is_checked_against_its_own_table(tmp_path):
    """The method reads two tables and never joins them. The other two keys belong to the table of `y`."""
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
        'resampling_unit = "inc"\ny_resampling_unit = "only_in_x"\noffset = "only_in_x"\n'
    )
    r = V.validate(tmp_path)
    keys = {p["key"] for p in r["problems"] if p["code"] == V.ERROR}
    assert keys == {"resampling_unit", "y_resampling_unit", "offset"}
    # Without a `y_resampling_unit`, it is the unit of the dataset of `y`.
    text = (tmp_path / "context.toml").read_text().replace('y_resampling_unit = "only_in_x"\n', "")
    text = text.replace('id = "deltas"', 'id = "deltas"\nresampling_unit = "only_in_x"')
    assert {p["key"] for p in V.validate(tmp_path, context_text=text)["problems"] if p["code"] == V.ERROR} == keys


# ------------------------------------------------------------------ the form of the file, and each method's own keys


def test_toml_syntax_error_returns_structured_error_instead_of_crashing(tmp_path):
    (tmp_path / "context.toml").write_text('[project]\nname = "unterminated\n')
    r = V.validate(tmp_path)
    assert r["n_errors"] == 1
    assert r["problems"][0]["category"] == "toml_syntax"

    (tmp_path / "context.toml").write_text('[project]\nname = "closed"\n')
    assert V.validate(tmp_path)["n_errors"] == 0


def test_project_table_and_conflicting_license_validation(tmp_path):
    (tmp_path / "context.toml").write_text("datasets = []\n")
    assert V.validate(tmp_path)["n_errors"] == 1

    (tmp_path / "context.toml").write_text('[project]\nname = "   "\n')
    assert V.validate(tmp_path)["n_errors"] == 1

    (tmp_path / "context.toml").write_text('[project]\nname = "p"\nlicense = "MIT"\nlicence = "Apache-2.0"\n')
    r_conf = V.validate(tmp_path)
    assert r_conf["n_errors"] == 1 and r_conf["problems"][0]["key"] == "project.license"

    (tmp_path / "context.toml").write_text('[project]\nname = "p"\nlicense = "MIT"\n')
    assert V.validate(tmp_path)["n_errors"] == 0


def test_dataset_schema_and_header_only_csv_validation(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "empty_rows.csv").write_text("session,face\n")

    # A table with a header and no rows is an error.
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "p"\n\n[[datasets]]\nid = "d1"\norigin = "computed"\nfiles = ["data/empty_rows.csv"]\n'
    )
    r_empty = V.validate(tmp_path)
    assert r_empty["n_errors"] == 1
    assert "has a header and no rows" in r_empty["problems"][0]["detail"]

    # One row is enough.
    (tmp_path / "data" / "empty_rows.csv").write_text("session,face\nS1,4\n")
    assert V.validate(tmp_path)["n_errors"] == 0

    # A table that a person supplied needs its source, the date and a sha256.
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "p"\n\n[[datasets]]\nid = "m1"\norigin = "manual"\nfiles = ["data/empty_rows.csv"]\n'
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

    # Two claims with one id.
    dup = base_txt + (
        '\n[[relationships]]\nid = "C1"\nx = "pairs.rho"\ny = "pairs.rho"\n'
        'kind = "value"\nmethod = "mean"\nclaimed = 1.0\nresampling_unit = "edge_id"\n'
    )
    r_dup = V.validate(d, context_text=dup)
    assert r_dup["n_errors"] == 1 and r_dup["problems"][0]["category"] == "duplicate_id"

    # A method that does not exist. The error lists those that do.
    bad_m = base_txt.replace('method = "mean"', 'method = "t_test"')
    r_m = V.validate(d, context_text=bad_m)
    assert r_m["n_errors"] == 1 and "pearson" in r_m["problems"][0]["detail"]

    # A kind that does not fit the method. The error names the one that does.
    bad_k = base_txt.replace('kind = "value"', 'kind = "correlation"')
    r_k = V.validate(d, context_text=bad_k)
    assert r_k["n_errors"] == 1 and "value" in r_k["problems"][0]["detail"]


def test_claimed_and_claimed_range_bounds_validation(tmp_path):
    d = _ctx(tmp_path)
    base_txt = (d / "context.toml").read_text()

    # "inf" in quotes is a text. TOML has inf as a number, and the error says to leave out the quotes.
    str_inf = base_txt.replace("claimed = 1.0", 'claimed_range = [0.0, "inf"]')
    r_inf = V.validate(d, context_text=str_inf)
    assert r_inf["n_errors"] == 1 and "without quotes" in r_inf["problems"][0]["detail"]

    # Without the quotes it is fine.
    bare_inf = base_txt.replace("claimed = 1.0", "claimed_range = [0.0, inf]")
    assert V.validate(d, context_text=bare_inf)["n_errors"] == 0

    # The lower end is above the upper one.
    rev = base_txt.replace("claimed = 1.0", "claimed_range = [5.0, 2.0]")
    assert V.validate(d, context_text=rev)["n_errors"] == 1

    # A claimed value has to be a number.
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

    # bedroc needs `alpha`, a number above 0.
    bad_bedroc = header + (
        '[[relationships]]\nid = "B"\nx = "d.label"\ny = "d.s1"\n'
        'kind = "correlation"\nmethod = "bedroc"\nclaimed = 0.5\n'
    )
    assert V.validate(tmp_path, context_text=bad_bedroc)["n_errors"] == 1
    assert V.validate(tmp_path, context_text=bad_bedroc + "alpha = 20.0\n")["n_errors"] == 0

    # roc_auc_difference needs a second score to compare with, the `baseline`.
    bad_rad = header + (
        '[[relationships]]\nid = "R"\nx = "d.label"\ny = "d.s1"\n'
        'kind = "correlation"\nmethod = "roc_auc_difference"\nclaimed = 0.0\n'
    )
    assert V.validate(tmp_path, context_text=bad_rad)["n_errors"] == 1
    ok_rad = bad_rad + 'baseline = "d.s2"\n'
    assert V.validate(tmp_path, context_text=ok_rad)["n_errors"] == 0

    # pool_check answers yes (1) or no (0), and only the yes can be claimed.
    bad_pc = header + (
        '[[relationships]]\nid = "P"\nx = "d.s1"\ny = "d.s1"\n'
        'kind = "value"\nmethod = "pool_check"\ngroup = "u"\nclaimed = 0\n'
    )
    assert V.validate(tmp_path, context_text=bad_pc)["n_errors"] == 1
    ok_pc = bad_pc.replace("claimed = 0", "claimed = 1")
    assert V.validate(tmp_path, context_text=ok_pc)["n_errors"] == 0

    # binomial_count compares with the share `p_null`, which has to lie between 0 and 1 and be neither.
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
    """The three methods that compare two predictions of a measured value need a `baseline`, which is the second
    prediction, and it has to stand in the same table as `y`."""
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

    # `tie_tol` is about ranks, so of these three only spearman_difference takes it.
    sp_tt = header + (
        '[[relationships]]\nid = "SP_TT"\nx = "d.x"\ny = "d.y"\n'
        'baseline = "d.b"\nkind = "correlation"\nmethod = "spearman_difference"\n'
        'claimed = 0.0\nresampling_unit = "u"\ntie_tol = 1e-6\n'
    )
    assert V.validate(tmp_path, context_text=sp_tt)["n_errors"] == 0
    for bad_m in ("pearson_difference", "mae_difference"):
        res_tt = V.validate(tmp_path, context_text=sp_tt.replace("spearman_difference", bad_m))
        assert res_tt["n_errors"] == 1 and res_tt["problems"][0]["key"] == "tie_tol"


def test_validate_research_schema_accepts_valid_and_rejects_defects(tmp_path):
    """The table `[research]` says how several AI agents work on a project. Each step here breaks one
    entry of it."""
    from claimcheck import scaffold

    proj = tmp_path / "rproj"
    scaffold.init_project(proj)
    assert V.validate(proj)["n_errors"] == 0

    good_text = (proj / "context.toml").read_text()

    bad_pattern = good_text.replace('pattern = "orchestrator-worker"', 'pattern = "ad_hoc"')
    r_pat = V.validate(proj, context_text=bad_pattern)
    assert r_pat["n_errors"] == 1 and r_pat["problems"][0]["key"] == "research.pattern"

    bad_path = good_text.replace('memory = "research/plan.md"', 'memory = "../outside.md"')
    r_path = V.validate(proj, context_text=bad_path)
    assert r_path["n_errors"] == 1 and r_path["problems"][0]["key"] == "research.memory"

    bad_bounds = good_text.replace("min_subagents = 2", "min_subagents = 9")
    r_bnd = V.validate(proj, context_text=bad_bounds)
    assert r_bnd["n_errors"] == 1 and "comparison" in r_bnd["problems"][0]["key"]

    bad_brief = good_text.replace('"task_boundaries"', '"other_field"')
    r_brf = V.validate(proj, context_text=bad_brief)
    assert r_brf["n_errors"] == 1 and "task_boundaries" in r_brf["problems"][0]["detail"]
