"""Unit tests for the claimcheck_foss_joss publishing scripts and configuration."""
from __future__ import annotations

import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import build_joss_submission as bjs  # noqa: E402
import verify_bundle as vb  # noqa: E402


def test_configs_parse_and_carry_zero_em_dashes() -> None:
    for rel in (
        "context.toml",
        "config/atoms.toml",
        "config/budget.toml",
        "config/claims.toml",
        "config/constants.toml",
        "config/figures.toml",
        "config/planted.toml",
        "config/planted_atoms_bad.toml",
        "config/planted_atoms_clean.toml",
        "config/required.toml",
        "config/typed_ok.toml",
    ):
        p = ROOT / rel
        raw = p.read_text(encoding="utf-8")
        if rel != "config/planted.toml":
            assert "\u2014" not in raw, f"Em dash found in {rel}"
        assert tomllib.loads(raw), f"Empty TOML in {rel}"

    planted = tomllib.loads((ROOT / "config" / "planted.toml").read_text(encoding="utf-8"))
    assert len(planted["bad"]) == 10
    assert len(planted["clean"]) == 8
    assert all("\u2014" not in c["text"] for c in planted["clean"])


def test_joss_yaml_and_verifier_two_sided() -> None:
    good_yaml = (
        "title: 'Claimcheck'\n"
        "tags:\n  - Python\n  - reproducibility\n  - provenance\n"
        "authors:\n  - name: Ben Cree\n    affiliation: '1'\n"
        "affiliations:\n  - name: RIKEN\n    index: '1'\n"
        "date: '11 December 2026'\n"
        "bibliography: paper.bib\n"
    )
    assert bjs.validate_joss_yaml(good_yaml)["bibliography"] == "paper.bib"
    ok, _ = vb.check_pdf_and_log(b"NOT_A_PDF", "This is pdfTeX,")
    assert not ok
    ok_ov, msg_ov = vb.check_pdf_and_log(
        b"%PDF-1.5\n" + b"x" * 6000 + b"\n%%EOF",
        "This is pdfTeX,\nOverfull \\hbox (12.4pt too wide) in paragraph",
    )
    assert not ok_ov and "overfull_hbox" in msg_ov
