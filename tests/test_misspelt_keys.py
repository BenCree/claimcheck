"""A misspelt key in a claim has no effect, so `validate` warns about it.

A limit that is written as `max_ci_widht` is not applied, and nobody would notice. Keys that claimcheck
does not know are allowed, because people keep notes in their claims. So the only ones reported are those
that are nearly a key claimcheck reads.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from claimcheck import figures, relate, validate
from claimcheck.relate import AGREES, UNVERIFIABLE

REPO = Path(__file__).resolve().parents[1]


def project(tmp_path: Path, extra: str) -> Path:
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "d.csv").write_text("g,v\n" + "".join(f"g{i // 5},{(i * 7) % 11}\n" for i in range(40)))
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "k"\n\n[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\n\n'
        '[[variables]]\ndataset = "d"\nname = "v"\nunit = "1"\n\n[[relationships]]\nid = "C1"\nx = "d.v"\ny = "d.v"\nkind = "value"\n'
        f'method = "mean"\nclaimed = 5.0\n{extra}\n'
    )
    return tmp_path


def found(root: Path) -> list[tuple[str, str, str]]:
    """What `validate` says about misspelt keys: how serious it is, the key, and the key that was meant."""
    return [
        (p["code"], p["key"], p["name"])
        for p in validate.validate(root)["problems"]
        if p.get("category") == "misspelt_key"
    ]


def test_a_misspelt_limit_is_reported_beside_the_verdict_it_would_have_changed(tmp_path):
    right = project(tmp_path / "right", 'resampling_unit = "g"\nmax_ci_width = 0.001')
    wrong = project(tmp_path / "wrong", 'resampling_unit = "g"\nmax_ci_widht = 0.001')
    assert relate.check(right)["relationships"][0]["verdict"] == UNVERIFIABLE and found(right) == []
    assert relate.check(wrong)["relationships"][0]["verdict"] == AGREES
    assert found(wrong) == [("warning", "max_ci_widht", "max_ci_width")]


@pytest.mark.parametrize(
    "typed, meant",
    [
        ("max_ci_widht", "max_ci_width"),
        ("max_width", "max_ci_width"),
        ("resampling_units", "resampling_unit"),
        ("resampling_unt", "resampling_unit"),
        ("claimed_rnage", "claimed_range"),
        ("Claimed_Range", "claimed_range"),
        ("tie_toll", "tie_tol"),
        ("kt", "kT"),
        ("n_perms", "n_perm"),
        ("baselines", "baseline"),
        ("claimed_family_alfa", "claimed_family_alpha"),
        ("claimed_ranges", "claimed_range"),
        ("family_methd", "family_method"),
        ("group_label", "group_labels"),
    ],
)
def test_near_misses_are_named(tmp_path, typed, meant):
    root = project(tmp_path, f'{typed} = "g"')
    assert found(root) == [("warning", typed, meant)]
    (p,) = [p for p in validate.validate(root)["problems"] if p.get("category") == "misspelt_key"]
    assert repr(typed) in p["detail"] and repr(meant) in p["detail"] and p["claim"] == "C1"


@pytest.mark.parametrize(
    "key",
    [
        "rationale",
        "owner",
        "doi",
        "tags",
        "x_label",
        "notes",
        "comment",
        "status",
        "reviewed_by",
        "source",
        "title",
        "titles",
        "description",
        "descriptions",
        "description_long",
        "commented",
    ],
)
def test_a_key_of_the_project_s_own_is_left_alone(tmp_path, key):
    assert found(project(tmp_path, f'{key} = "text"')) == []


@pytest.mark.parametrize(
    "key", ["claimed_note", "claimed_reason", "claimed_by", "claimed_on", "max_ci_width_note", "evidence_url"]
)
@pytest.mark.parametrize(
    "claim", [{"claimed": 5.0}, {"claimed_range": [4.0, 6.0]}, {}], ids=["point", "range", "neither"]
)
def test_a_remark_on_a_key_is_not_a_misspelling_of_another(claim, key):
    """`claimed_note = "from the 2021 paper"` is a remark on `claimed`, and nobody meant `claimed_range`."""
    assert validate.misspelt_keys(claim | {key: "text"}) == []


def test_a_key_beside_the_one_it_resembles_is_not_a_misspelling_of_it():
    other = {"resampling_units": "one series per lab"}
    assert validate.misspelt_keys({"resampling_unit": "g", **other}) == []
    assert validate.misspelt_keys(other) == [("resampling_units", "resampling_unit")]


@pytest.mark.parametrize("typed", ["resampling_units", "resample_unit", "resampling_untis"])
def test_a_misspelt_unit_on_a_dataset_is_reported_too(tmp_path, typed):
    """Without it, a claim that names no unit of its own would take the rows of the table as independent."""
    root = project(tmp_path, "")
    text = (root / "context.toml").read_text()
    (root / "context.toml").write_text(
        text.replace(
            'files = ["d.csv"]\n', f'files = ["d.csv"]\n{typed} = "g"\nresampling_note = "five rows per lab"\n'
        )
    )
    assert found(root) == [("warning", typed, "resampling_unit")]


def test_it_is_a_warning_and_does_not_block(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "stdout", sys.stderr)
    assert validate.main([str(project(tmp_path, 'resampling_unt = "g"')), "--check"]) == 0


def test_every_key_the_package_reads_from_a_claim_is_in_the_list():
    """Keys are compared with the list `RELATIONSHIP_KEYS`. One that is read but not listed would never be
    suggested, and it could be reported as a mistake although it works."""
    # Collect every `rel.get("...")` and `rel["..."]` from the source.
    read: set[str] = set()
    for module in (relate, figures):
        for node in ast.walk(ast.parse(Path(module.__file__).read_text())):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
                and node.args
            ):
                owner, key = node.func.value, node.args[0]
            elif isinstance(node, ast.Subscript):
                owner, key = node.value, node.slice
            else:
                continue
            of_a_claim = (isinstance(owner, ast.Name) and owner.id == "rel") or (
                isinstance(owner, ast.Subscript) and isinstance(owner.value, ast.Name) and owner.value.id == "rels"
            )
            if of_a_claim and isinstance(key, ast.Constant) and isinstance(key.value, str):
                read.add(key.value)
    assert {"max_ci_width", "resampling_unit", "claimed_range", "family", "claimed_family_alpha", "join"} <= read
    assert read | {"plot", "group_labels"} <= relate.RELATIONSHIP_KEYS, sorted(read - relate.RELATIONSHIP_KEYS)


def test_every_method_and_key_is_in_the_documents():
    """Whoever adds a method or a key has to describe it too, or nobody will find it."""
    readme, reference = ((REPO / name).read_text() for name in ("README.md", "docs/REFERENCE.md"))
    assert not [m for m in relate.ESTIMATORS if f"`{m}`" not in readme or f"`{m}`" not in reference]
    assert not [k for k in relate.RELATIONSHIP_KEYS if f"`{k}`" not in reference]


def test_no_shipped_context_is_told_it_misspelt_a_key():
    names = subprocess.run(
        ["git", "ls-files", "*context*.toml"], cwd=REPO, capture_output=True, text=True, check=False
    ).stdout.split()
    paths = [REPO / n for n in names] or [p for p in REPO.rglob("*context*.toml") if ".git" not in p.parts]
    seen = 0
    for p in paths:
        for rel in tomllib.loads(p.read_text()).get("relationships", []):
            seen += 1
            assert validate.misspelt_keys(rel) == [], f"{p}: {rel.get('id')}"
    assert seen > 50
