"""The referencing checklist (Penders 2018) earns its own test, because a
check that cannot fail has not checked anything (`bestpractices/__init__.py`).
Each check is exercised on a project that should PASS it and one that should
FAIL it, built in a tmp_path so nothing here touches the repo under check."""

from __future__ import annotations

import json
from pathlib import Path

from bestpractices import Context, FAIL, NA, PASS, UNTESTABLE
from bestpractices.referencing import (
    CHECKS,
    _rule1_resolvable_identifier,
    _rule2_text_was_read,
    _rule2_unread_not_quoted,
    _rule3_quote_is_substring,
    _rule4_qualifier_is_the_papers,
)

_PAPER = "The only way to identify whether its content is relevant is to read it in full."


def _project(tmp_path: Path, rows: list[dict], *, fulltext: str | None = _PAPER) -> Context:
    lit = tmp_path / "literature"
    lit.mkdir(parents=True, exist_ok=True)
    if fulltext is not None:
        (lit / "fulltext").mkdir(exist_ok=True)
        (lit / "fulltext" / "paper.txt").write_text(fulltext)
    (lit / "quotes.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return Context(root=tmp_path)


def test_every_check_runs_on_the_module() -> None:
    assert [c.id for c in CHECKS] == ["ref-01", "ref-02", "ref-03", "ref-04", "ref-05"]
    assert [c.severity for c in CHECKS] == ["must", "must", "must", "should", "should"]


def test_no_ledger_and_no_citations_is_na(tmp_path: Path) -> None:
    assert _rule2_text_was_read(Context(root=tmp_path)).status == NA


def test_prose_cites_but_no_ledger_is_untestable_not_a_pass(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "notes.md").write_text("As shown by Smith et al. (PMID 123)...")
    assert _rule2_text_was_read(Context(root=tmp_path)).status == UNTESTABLE


def test_rule2_requires_a_provenance_tag(tmp_path: Path) -> None:
    good = _project(tmp_path, [{"id": "a", "doi": "10.1/x", "provenance": "verified",
                                "quote": _PAPER, "fulltext": "literature/fulltext/paper.txt"}])
    assert _rule2_text_was_read(good).status == PASS
    bad = _project(tmp_path, [{"id": "a", "doi": "10.1/x", "quote": _PAPER}])
    assert _rule2_text_was_read(bad).status == FAIL


def test_rule3_verified_quote_must_be_an_exact_substring(tmp_path: Path) -> None:
    good = _project(tmp_path, [{"id": "a", "doi": "10.1/x", "provenance": "verified",
                                "quote": "read it in full", "fulltext": "literature/fulltext/paper.txt"}])
    assert _rule3_quote_is_substring(good).status == PASS
    # one word changed -> not a substring
    bad = _project(tmp_path, [{"id": "a", "doi": "10.1/x", "provenance": "verified",
                               "quote": "read it in part", "fulltext": "literature/fulltext/paper.txt"}])
    assert _rule3_quote_is_substring(bad).status == FAIL


def test_rule3_is_untestable_when_nothing_claims_to_be_verbatim(tmp_path: Path) -> None:
    ctx = _project(tmp_path, [{"id": "a", "doi": "10.1/x", "provenance": "record_only"}])
    assert _rule3_quote_is_substring(ctx).status == UNTESTABLE


def test_rule2_an_unread_source_may_not_be_quoted(tmp_path: Path) -> None:
    bad = _project(tmp_path, [{"id": "a", "doi": "10.1/x", "provenance": "record_only",
                               "quote": "words nobody read"}])
    assert _rule2_unread_not_quoted(bad).status == FAIL
    good = _project(tmp_path, [{"id": "a", "doi": "10.1/x", "provenance": "record_only"}])
    assert _rule2_unread_not_quoted(good).status == PASS


def test_rule4_a_paraphrase_may_not_inflate_a_hedge(tmp_path: Path) -> None:
    hedged = "these data suggest that noise masks differences"
    bad = _project(tmp_path, [{"id": "a", "doi": "10.1/x", "provenance": "verified",
                               "quote": hedged, "fulltext": "literature/fulltext/paper.txt",
                               "paraphrase": "the authors show that noise masks differences"}],
                   fulltext=hedged)
    assert _rule4_qualifier_is_the_papers(bad).status == FAIL
    good = _project(tmp_path, [{"id": "a", "doi": "10.1/x", "provenance": "verified",
                                "quote": hedged, "fulltext": "literature/fulltext/paper.txt",
                                "paraphrase": "the authors suggest that noise masks differences"}],
                    fulltext=hedged)
    assert _rule4_qualifier_is_the_papers(good).status == PASS


def test_rule1_a_source_needs_a_doi_or_a_canon_flag(tmp_path: Path) -> None:
    bad = _project(tmp_path, [{"id": "a", "provenance": "not_read"}])
    assert _rule1_resolvable_identifier(bad).status == FAIL
    canon = _project(tmp_path, [{"id": "a", "provenance": "not_read", "canon": True}])
    assert _rule1_resolvable_identifier(canon).status == PASS
