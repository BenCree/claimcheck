"""Two-sided tests for claimcheck.dashboard (one figure per claim, phosphor style, auto-open)."""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import pytest

from claimcheck import dashboard as D

# Minimal valid 1x1 PNG bytes.
_PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _fixture(tmp_path: Path, *, with_figures: bool = True) -> Path:
    (tmp_path / "results").mkdir()
    claims = {
        "project": "dice_demo",
        "relate_sha256": "0123456789abcdef",
        "context_sha256": "fedcba9876543210",
        "n_spec_errors": 0,
        "verdicts": {"agrees": 1, "refuted": 1},
        "relationships": [
            {
                "id": "D1_die_C_is_fair",
                "x": "die_C.face",
                "y": "die_C.face",
                "kind": "value",
                "method": "mean",
                "claimed": 3.5,
                "estimate": 4.045,
                "ci_lo": 3.917,
                "ci_hi": 4.177,
                "resampling_unit": "session",
                "n_units": 60,
                "verdict": "refuted",
                "why": "claimed 3.5 lies OUTSIDE [3.917, 4.177]",
                "evidence": {"source": "Fair die null."},
            },
            {
                "id": "CTL1_fair_control_CONTROL",
                "x": "die_A.face",
                "y": "die_A.face",
                "kind": "value",
                "method": "mean",
                "claimed": 3.5,
                "estimate": 3.49,
                "ci_lo": 3.35,
                "ci_hi": 3.63,
                "resampling_unit": "session",
                "n_units": 60,
                "verdict": "agrees",
                "why": "claimed 3.5 lies inside [3.350, 3.630]",
                "evidence": {"source": "Control: fair die."},
            },
        ],
    }
    (tmp_path / "results" / "claims.json").write_text(json.dumps(claims))
    if with_figures:
        fdir = tmp_path / "figures" / "claims"
        fdir.mkdir(parents=True)
        for cid in ("D1_die_C_is_fair", "CTL1_fair_control_CONTROL"):
            (fdir / f"{cid}.png").write_bytes(_PNG_1X1)
            (fdir / f"{cid}.commentary.md").write_text(f"Commentary for {cid}.\n")
        (fdir / "index.json").write_text(json.dumps([
            {
                "id": cid,
                "figure": f"figures/claims/{cid}.png",
                "commentary": f"figures/claims/{cid}.commentary.md",
            }
            for cid in ("D1_die_C_is_fair", "CTL1_fair_control_CONTROL")
        ]))
    return tmp_path


def test_dashboard_renders_one_card_and_one_inlined_figure_per_claim(tmp_path):
    root = _fixture(tmp_path, with_figures=True)
    out = D.build(root)
    assert out == root / "results" / "dashboard.html"
    text = out.read_text()
    assert "--bg:#050a06" in text and "border-radius:0" in text
    assert text.count("data:image/png;base64,") == 2
    assert "D1_die_C_is_fair" in text and "Commentary for D1_die_C_is_fair." in text
    assert "v-refuted" in text
    assert "v-ctl" in text, "controls use neutral --ctl colour rather than result colour"


def test_dashboard_without_figures_still_builds_and_marks_missing(tmp_path):
    root = _fixture(tmp_path, with_figures=False)
    out = D.build(root)
    text = out.read_text()
    assert text.count("data:image/png;base64,") == 0
    assert "[no figure rendered" in text


def test_dashboard_refuses_directory_without_claims(tmp_path):
    with pytest.raises(FileNotFoundError):
        D.build(tmp_path)


def test_dashboard_cli_open_calls_webbrowser_when_display_present(tmp_path, monkeypatch):
    root = _fixture(tmp_path, with_figures=True)
    opened: list[str] = []
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(D.webbrowser, "open", lambda uri: opened.append(uri) or True)
    rc = D.main([str(root), "--open"])
    assert rc == 0
    assert opened == [(root / "results" / "dashboard.html").resolve().as_uri()]


def test_dashboard_step_and_copy_controls_are_clickable_buttons(tmp_path):
    root = _fixture(tmp_path, with_figures=True)
    text = D.build(root).read_text()
    for btn_id in ("btn-step-1", "btn-step-2", "btn-step-3", "btn-step-4", "btn-copy-claude", "btn-copy-mcp", "btn-copy-agy", "btn-refresh", "cc-ask"):
        assert f"id='{btn_id}'" in text, f"missing button {btn_id}"
        assert f"getElementById('{btn_id}').addEventListener('click'" in text, f"missing click handler for {btn_id}"
    assert "1. CONNECT YOUR LLM VIA MCP</button>" in text


def test_open_dashboard_skips_browser_on_headless_linux(tmp_path, monkeypatch):
    root = _fixture(tmp_path, with_figures=True)
    out = D.build(root)
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    called = []
    monkeypatch.setattr(D.webbrowser, "open", lambda uri: called.append(uri) or True)
    assert D.open_dashboard(out) is False
    assert called == []
