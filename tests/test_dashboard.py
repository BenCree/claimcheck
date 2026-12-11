"""Two-sided tests for claimcheck.dashboard (side-by-side figure + SVG CI box, server resilience)."""
from __future__ import annotations

import base64
import gzip
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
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
                "status": "falsified",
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
                "status": "measured",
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
    assert "repeating-linear-gradient" not in text, "CRT scanline overlay should be removed"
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


def _lingering_opener(tmp_path: Path) -> tuple[Path, Path]:
    """A fake xdg-open that records its argument and then stays alive, as a browser does."""
    bindir = tmp_path / "fakebin"
    bindir.mkdir()
    marker = tmp_path / "opened.txt"
    opener = bindir / "xdg-open"
    opener.write_text(f'#!/bin/sh\necho "$1" >> {marker}\nsleep {_LINGER_S}\n')
    opener.chmod(0o755)
    return bindir, marker


def _wait_for(path: Path, seconds: float = 5.0) -> str:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if path.is_file() and path.read_text().strip():
            return path.read_text().strip()
        time.sleep(0.05)
    return ""


# The fake browser outlives every timeout below, so a launch that hands it our pipes shows up as a timeout.
_LINGER_S = 40
_REPO = Path(__file__).resolve().parents[1]
linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="xdg-open is the Linux opener")


@linux_only
def test_dashboard_cli_open_launches_the_opener_when_display_present(tmp_path, monkeypatch):
    root = _fixture(tmp_path, with_figures=True)
    bindir, marker = _lingering_opener(tmp_path)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("DISPLAY", ":0")
    assert D.main([str(root), "--open"]) == 0
    assert _wait_for(marker) == (root / "results" / "dashboard.html").resolve().as_uri()


@linux_only
def test_an_opened_browser_does_not_hold_the_callers_pipes(tmp_path):
    """The 2026-12-04 hang: a caller capturing output waited for EOF while the browser kept the pipes."""
    root = _fixture(tmp_path, with_figures=True)
    bindir, marker = _lingering_opener(tmp_path)
    env = {**os.environ, "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}", "DISPLAY": ":0",
           "PYTHONPATH": str(_REPO)}
    r = subprocess.run([sys.executable, "-m", "claimcheck.dashboard", str(root), "--open"],
                       capture_output=True, text=True, env=env, timeout=_LINGER_S / 2)
    assert r.returncode == 0, r.stderr[-2000:]
    assert _wait_for(marker), "the opener was never launched"


@linux_only
def test_check_claims_opens_the_dashboard_only_when_asked(tmp_path):
    """Opt-in: no browser by default, even with a display; `CLAIMCHECK_OPEN_DASHBOARD=1` opens one and returns."""
    from _snakemake import snakemake_cmd, why_not
    from test_context_retrigger import CONTEXT, ROWS, SNAKEFILE

    from claimcheck.workflow import RULES

    if snakemake_cmd() is None:
        pytest.skip(why_not())
    proj = tmp_path / "fixture"
    (proj / "data").mkdir(parents=True)
    (proj / "context.toml").write_text(CONTEXT.lstrip())
    (proj / "data" / "rows.csv").write_text(ROWS)
    (proj / "Snakefile").write_text(SNAKEFILE.format(repo=str(_REPO), rules=RULES).lstrip())
    bindir, marker = _lingering_opener(tmp_path)
    env = {k: v for k, v in os.environ.items() if k != "CLAIMCHECK_OPEN_DASHBOARD"}
    env.update({"PATH": f"{bindir}{os.pathsep}{env['PATH']}", "DISPLAY": ":0", "PYTHONPATH": str(_REPO),
                "CLAIMCHECK_PY": sys.executable})

    def run(*extra: str, **more: str) -> subprocess.CompletedProcess:
        return subprocess.run([*snakemake_cmd(), "-c1", "results/claims.json", *extra], capture_output=True,
                              text=True, cwd=str(proj), env={**env, **more}, timeout=_LINGER_S / 2)

    r = run()
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
    assert (proj / "results" / "dashboard.html").is_file()
    assert not _wait_for(marker, seconds=1.0), "a browser was opened without CLAIMCHECK_OPEN_DASHBOARD=1"

    r = run("-f", CLAIMCHECK_OPEN_DASHBOARD="1")
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
    assert _wait_for(marker) == (proj / "results" / "dashboard.html").resolve().as_uri()


def test_dashboard_step_and_copy_controls_are_clickable_buttons(tmp_path):
    root = _fixture(tmp_path, with_figures=True)
    text = D.build(root).read_text()
    for btn_id in (
        "btn-step-1", "btn-step-2", "btn-step-3", "btn-step-4",
        "btn-auto-mcp", "btn-copy-claude", "btn-copy-mcp", "btn-copy-agy",
        "btn-refresh", "cc-ask",
    ):
        assert f"id='{btn_id}'" in text, f"missing button {btn_id}"
        assert f"getElementById('{btn_id}').addEventListener('click'" in text, f"missing click handler for {btn_id}"
    assert "1. CONNECT YOUR LLM VIA MCP</button>" in text
    assert "claude mcp add -s local claimcheck" in text
    assert "claude mcp add -s user" not in text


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


def test_dashboard_server_api_ask_proxies_without_cors(tmp_path, monkeypatch):
    root = _fixture(tmp_path, with_figures=True)
    html_text = D.render(root)
    assert "id='cc-provider'" in html_text
    assert "fetch('/api/ask'" in html_text

    seen: list[dict] = []

    def _fake_ask(exp_root, *, provider, prompt, model="", url="", api_key=""):
        seen.append({"root": exp_root, "provider": provider, "prompt": prompt, "model": model})
        if provider == "broken":
            raise RuntimeError("backend down")
        return "Roll die_01, die_02, die_03 on felt.", f"{provider}:mock"

    monkeypatch.setattr(D, "_ask_llm", _fake_ask)
    server = D.create_server(root, port=0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        # GET / serves live dashboard HTML
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            assert resp.status == 200
            assert "claimcheck :: dice_demo" in resp.read().decode("utf-8")

        # POST /api/ask returns JSON reply
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/ask",
            data=json.dumps({"provider": "claude-cli", "prompt": "What next?"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        assert data["ok"] is True
        assert data["by"] == "claude-cli:mock"
        assert "die_01" in data["reply"]
        assert seen[0]["prompt"] == "What next?"

        # Backend failure returns structured JSON error (502), never crashes server
        req_bad = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/ask",
            data=json.dumps({"provider": "broken", "prompt": "What next?"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(req_bad, timeout=5)
        assert exc.value.code == 502
        err_doc = json.loads(exc.value.read().decode("utf-8"))
        assert err_doc["ok"] is False and "backend down" in err_doc["error"]
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=2)


def test_side_by_side_figure_and_svg_ci_boxes_cover_point_range_pool_check_and_p_null(tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "dice_lab.py").write_text("# tutorial marker\n")
    claims = {
        "project": "ci_showcase",
        "relate_sha256": "aaaa1111bbbb2222",
        "context_sha256": "cccc3333dddd4444",
        "n_spec_errors": 1,
        "verdicts": {"agrees": 2, "refuted": 2, "unverifiable": 2},
        "relationships": [
            {
                "id": "C1_supported_binomial",
                "x": "die.is_six",
                "y": "die.is_six",
                "kind": "value",
                "method": "binomial_count",
                "claimed": 0.167,
                "estimate": 0.172,
                "ci_lo": 0.141,
                "ci_hi": 0.206,
                "resampling_unit": "session",
                "n_units": 60,
                "p_value": 0.868,
                "p_null": 0.167,
                "verdict": "agrees",
                "why": "claimed 0.167 lies within [0.141, 0.206]",
                "evidence": {"source": "Six-rate matches 1/6 on fair die."},
            },
            {
                "id": "C2_refuted_point",
                "x": "die.face",
                "y": "die.face",
                "kind": "value",
                "method": "mean",
                "claimed": 3.5,
                "estimate": 4.045,
                "ci_lo": 3.917,
                "ci_hi": 4.177,
                "resampling_unit": "session",
                "n_units": 60,
                "verdict": "refuted",
                "status": "falsified",
                "why": "claimed 3.5 lies OUTSIDE [3.917, 4.177]",
                "evidence": {"source": "Loaded die face mean."},
            },
            {
                "id": "C3_open_range_straddle",
                "x": "die.face",
                "y": "die.face",
                "kind": "value",
                "method": "mean",
                "claimed_range": [3.65, "inf"],
                "estimate": 3.72,
                "ci_lo": 3.41,
                "ci_hi": 4.03,
                "resampling_unit": "session",
                "n_units": 8,
                "verdict": "unverifiable",
                "why": "95% CI straddles lower bound 3.65",
                "evidence": {"source": "Underpowered positive bias zone."},
            },
            {
                "id": "C4_control_KNOWN_ANSWER",
                "x": "die.face",
                "y": "die.face_copy",
                "kind": "correlation",
                "method": "pearson",
                "claimed": 1.0,
                "estimate": 1.0,
                "ci_lo": 1.0,
                "ci_hi": 1.0,
                "resampling_unit": "session",
                "n_units": 60,
                "r_squared": 1.0,
                "verdict": "agrees",
                "why": "claimed 1.0 lies within [1.000, 1.000]",
                "evidence": {"source": "Known answer: exact copy."},
            },
            {
                "id": "C5_pool_check_fail",
                "x": "series.pIC50",
                "y": "series.pIC50",
                "kind": "value",
                "method": "pool_check",
                "claimed": 1.0,
                "estimate": 0.0,
                "ci_lo": None,
                "ci_hi": None,
                "resampling_unit": "series",
                "n_units": 5,
                "verdict": "refuted",
                "why": "pooling is NOT justified, bf: Brown-Forsythe p = 0.012 is not above 0.1",
                "pool_criteria": {
                    "fmax": {"result": "pass", "variance_ratio": 2.1, "threshold": 4.5, "informative": True},
                    "bf": {"result": "fail", "p_value": 0.012, "threshold": 0.10, "informative": True},
                    "protocol": {"result": "not_computed", "reason": "no protocol column"},
                },
                "evidence": {"source": "Homogeneity check across series."},
            },
            {
                "id": "C6_spec_error_unmeasured",
                "x": "die.missing_col",
                "y": "die.missing_col",
                "kind": "value",
                "method": "mean",
                "claimed": 3.5,
                "estimate": None,
                "ci_lo": None,
                "ci_hi": None,
                "spec_error": True,
                "spec_error_key": "x_or_y",
                "verdict": "unverifiable",
                "why": "the data has no column missing_col",
            },
        ],
    }
    (tmp_path / "results" / "claims.json").write_text(json.dumps(claims))
    text = D.render(tmp_path)

    # Overview forest table + side-by-side figure & CI panels on all 6 claims
    assert "All Claims Overview (Confidence Intervals at a Glance)" in text
    assert text.count("class='mini-ci-svg'") == 6
    assert text.count("class='fig-panel'") == 6
    assert text.count("class='ci-panel'") == 6
    assert text.count("viewBox='0 0 520 156'") == 6

    # Green, red, amber, and control dots + plain-English rulings + p_null formatting
    assert "ci-dot-agrees" in text
    assert "ci-dot-refuted" in text
    assert "ci-dot-unverifiable" in text
    assert "ci-dot-ctl" in text
    assert "CONTROL · AGREES" in text
    assert "PREDICTED: 0.167" in text
    assert "PREDICTED ZONE: [3.65, inf]" in text
    assert "+inf &#9654;" in text
    assert "p = 0.868 (vs 0.167)" in text
    assert "Prediction sits inside 95% CI -&gt; supported" in text
    assert "Entire 95% CI misses prediction -&gt; refuted" in text
    assert "collect more sessions" in text

    # Pool check criterion boxes + spec-error diagnostic SVG
    assert "ci-pool-svg" in text
    assert "Hartley F-max" in text and "Brown-Forsythe" in text and "Protocol Homogeneity" in text
    assert "ci-diag-svg" in text
    assert "SPECIFICATION ERROR" in text

    # Tutorial guide & drug discovery mapping table shown when dice_lab.py is present
    assert "How Claimcheck Works (Referee Grading AI Claims)" in text
    assert "Why Dice? How This Maps Directly to Drug Discovery" in text

    # Every inline SVG must parse as strict well-formed XML, including open-left (-inf) ranges
    import xml.etree.ElementTree as ET

    svgs = re.findall(r"<svg\b.*?</svg>", text, flags=re.S)
    assert len(svgs) >= 15
    for svg_str in svgs:
        ET.fromstring(svg_str)

    left_open_svg = D._render_ci_svg({
        "id": "C_left_open",
        "method": "mean_diff",
        "claimed_range": ["-inf", -0.2],
        "estimate": -0.55,
        "ci_lo": -0.78,
        "ci_hi": -0.32,
        "verdict": "agrees",
    })
    assert "&#9664; -inf" in left_open_svg
    ET.fromstring(left_open_svg)



def test_open_questions_badge_and_state_count_only_unanswered_questions(tmp_path):
    root = _fixture(tmp_path, with_figures=False)
    proposals = {
        "project": "dice_demo",
        "questions": [
            {
                "id": "Q_REFUTED_D1",
                "kind": "refuted",
                "question": "Why did die_C deviate from 3.5?",
                "suggested_experiment": "Compare die_C vs die_A.",
                "answer": None,
            }
        ],
    }
    prop_path = root / "results" / "proposals.json"
    prop_path.write_text(json.dumps(proposals))

    # Unanswered side: OPEN QUESTIONS: 1 and CC_STATE / _dashboard_state hold 1 item
    html_open = D.render(root)
    assert "OPEN QUESTIONS: 1" in html_open
    assert "ANSWERED:" not in html_open
    m_open = re.search(r"const CC_STATE=(\{.*?\});function ccCopy", html_open)
    assert m_open is not None
    assert len(json.loads(m_open.group(1))["open_questions"]) == 1
    assert len(D._dashboard_state(root)["open_questions"]) == 1

    # Answered side: OPEN QUESTIONS drops to 0, ANSWERED: 1 appears, state open_questions is empty
    proposals["questions"][0]["answer"] = {
        "answered_by": "claude-mcp",
        "answered_at": "2026-12-03T07:00:00Z",
        "proposed_experiment": "Run paired mean_diff between die_C and die_A over 60 sessions.",
        "expected_cost": "1 s CPU",
        "next_claim_toml": '[[relationships]]\nid = "D2"\n',
    }
    prop_path.write_text(json.dumps(proposals))

    html_answered = D.render(root)
    assert "OPEN QUESTIONS: 0" in html_answered
    assert "ANSWERED: 1" in html_answered
    assert "Run paired mean_diff between die_C and die_A" in html_answered
    m_ans = re.search(r"const CC_STATE=(\{.*?\});function ccCopy", html_answered)
    assert m_ans is not None
    assert json.loads(m_ans.group(1))["open_questions"] == []
    assert D._dashboard_state(root)["open_questions"] == []


def test_commentary_deduplicates_auto_generated_markdown_and_preserves_custom_text(tmp_path):
    root = _fixture(tmp_path, with_figures=True)
    fdir = root / "figures" / "claims"
    # Overwrite first claim's commentary with 5-paragraph auto-generated figures.commentary() output
    auto_md = "\n\n".join([
        "# D1_die_C_is_fair",
        "Fair die null.",
        "mean = 4.045, 95% CI [3.917, 4.177] over 60 session(s); claimed 3.5: REFUTED.",
        "System dice_demo; 600 rows, level toy; data die_C: data/die_C.csv",
        "Two-panel figure over 600 observations from data/die_C.csv (60 session(s)).",
    ]) + "\n"
    (fdir / "D1_die_C_is_fair.commentary.md").write_text(auto_md)
    # Keep second claim's custom commentary ("Commentary for CTL1_fair_control_CONTROL.\n")

    html_text = D.render(root)
    assert "# D1_die_C_is_fair" not in html_text
    assert "mean = 4.045, 95% CI [3.917, 4.177] over 60 session(s); claimed 3.5: REFUTED." not in html_text
    assert "Two-panel figure over 600 observations from data/die_C.csv" in html_text
    assert "System dice_demo; 600 rows, level toy" in html_text
    assert "Commentary for CTL1_fair_control_CONTROL." in html_text


def test_live_server_lazy_figures_etag_304_favicon_gzip_mid_build_recovery_and_500(tmp_path, monkeypatch, capsys):
    root = _fixture(tmp_path, with_figures=True)
    server = D.create_server(root, port=0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"

        # 1. Cold mid-pipeline recovery BEFORE any cached HTML exists
        claims_file = root / "results" / "claims.json"
        saved_claims = claims_file.read_text()
        claims_file.unlink()
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            assert resp.status == 200
            cold_body = resp.read().decode("utf-8")
            assert "PIPELINE RUNNING" in cold_body
            assert "http-equiv='refresh'" in cold_body
        with urllib.request.urlopen(f"{base}/api/status", timeout=5) as resp:
            st_doc = json.loads(resp.read().decode("utf-8"))
            assert st_doc["ok"] is True and st_doc["pipeline_running"] is True
        claims_file.write_text(saved_claims)

        # 2. Normal GET / uses lazy /figures/claims/<id>.png?v=... URLs (zero base64 bloat)
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            assert resp.status == 200
            live_html = resp.read().decode("utf-8")
        assert "data:image/png;base64," not in live_html
        assert "/figures/claims/D1_die_C_is_fair.png?v=" in live_html
        assert "decoding='async'" in live_html
        assert server.request_queue_size >= 64

        # 3. GET / with Accept-Encoding: gzip returns gzipped HTML
        gz_req = urllib.request.Request(f"{base}/", headers={"Accept-Encoding": "gzip"})
        with urllib.request.urlopen(gz_req, timeout=5) as resp:
            assert resp.headers.get("Content-Encoding") == "gzip"
            decompressed = gzip.decompress(resp.read()).decode("utf-8")
            assert "D1_die_C_is_fair" in decompressed

        # 4. GET /figures/claims/<id>.png serves PNG with ETag + Cache-Control, then 304 Not Modified
        with urllib.request.urlopen(f"{base}/figures/claims/D1_die_C_is_fair.png", timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers.get("Content-Type") == "image/png"
            assert "max-age=3600" in (resp.headers.get("Cache-Control") or "")
            etag = resp.headers.get("ETag")
            assert etag
            assert resp.read() == _PNG_1X1

        cond_req = urllib.request.Request(
            f"{base}/figures/claims/D1_die_C_is_fair.png",
            headers={"If-None-Match": etag},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_304:
            urllib.request.urlopen(cond_req, timeout=5)
        assert exc_304.value.code == 304

        # Path traversal attempt is rejected with 404
        for bad_path in ("/figures/claims/..%2F..%2Fresults%2Fclaims.json", "/figures/claims/missing.png"):
            with pytest.raises(urllib.error.HTTPError) as exc_404:
                urllib.request.urlopen(f"{base}{bad_path}", timeout=5)
            assert exc_404.value.code == 404

        # 5. GET /favicon.ico returns 204 No Content without touching claims.json
        with urllib.request.urlopen(f"{base}/favicon.ico", timeout=5) as resp:
            assert resp.status == 204
            assert resp.read() == b""

        # 6. GET /api/status reports mtime and claim count
        with urllib.request.urlopen(f"{base}/api/status", timeout=5) as resp:
            st_ok = json.loads(resp.read().decode("utf-8"))
            assert st_ok["ok"] is True and st_ok["n_claims"] == 2 and st_ok["claims_mtime_ns"] is not None

        # 7. Warm mid-build recovery: truncated/unlinked claims.json returns 200 with cached snapshot + banner
        claims_file.write_text("{truncated json")
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            assert resp.status == 200
            warm_body = resp.read().decode("utf-8")
            assert "PIPELINE RUNNING" in warm_body
            assert "D1_die_C_is_fair" in warm_body, "cached snapshot should remain visible during rebuild"
        claims_file.write_text(saved_claims)

        # 8. Unexpected internal exception logs to stderr and returns HTTP 500 with escaped message
        def _boom(*_a, **_kw):
            raise ValueError("unexpected <crash> in render")

        monkeypatch.setattr(D, "render", _boom)
        with pytest.raises(urllib.error.HTTPError) as exc_500:
            urllib.request.urlopen(f"{base}/", timeout=5)
        assert exc_500.value.code == 500
        err_html = exc_500.value.read().decode("utf-8")
        assert "unexpected &lt;crash&gt; in render" in err_html
        captured = capsys.readouterr()
        assert "[claimcheck.dashboard] ERROR" in captured.err
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=2)


def test_gpu_status_and_png_base64_caches_avoid_redundant_work(tmp_path):
    D._local_gpu_status.cache_clear()
    first_gpu = D._local_gpu_status()
    second_gpu = D._local_gpu_status()
    assert first_gpu == second_gpu
    assert D._local_gpu_status.cache_info().hits >= 1

    png = tmp_path / "fig.png"
    png.write_bytes(_PNG_1X1)
    u1 = D._inline_png(png)
    u2 = D._inline_png(png)
    assert u1 == u2 and u1.startswith("data:image/png;base64,")

    # Changing file size/content invalidates the cache key automatically
    png.write_bytes(_PNG_1X1 + b"\x00")
    u3 = D._inline_png(png)
    assert u3 != u1


def test_structured_belief_untruncated_rdf_graph_and_multi_tutorial_switcher(tmp_path):
    tuts = tmp_path / "tutorials"
    t1 = tuts / "T001_loaded_dice_and_claims"
    t2 = tuts / "T002_moonshot_screening_and_paired_ci"
    for td in (t1, t2):
        td.mkdir(parents=True)
        (td / "Snakefile").write_text("rule all:\n    input: 'results/claims.json'\n")
        (td / "context.toml").write_text('[project]\nname = "t"\n')
    _fixture(t1, with_figures=True)

    # Large belief document (>4,500 chars) + graph.ttl
    belief = {
        "nodes": [{"id": f"n_{i}", "kind": "method", "label": "x" * 120} for i in range(35)],
        "claims": [{"subject": "n_0", "predicate": "depends_on", "object": "n_1", "status": "falsified", "tested_by": "D1_die_C_is_fair"}],
        "open_questions": [{"subject": "n_1", "predicate": "approximates", "object": "n_2", "status": "assumed"}],
        "caveats": [{"artefact": "shortlist", "status": "falsified", "claim": "n_0 --depends_on--> n_1", "recomputed_from": "D1_die_C_is_fair", "why": "refuted"}],
    }
    (t1 / "results" / "belief.json").write_text(json.dumps(belief))
    (t1 / "results" / "graph.ttl").write_text("@prefix tl: <https://w3id.org/claimcheck#> .\n<urn:r1> a tl:Relationship .\n")

    html_static = D.render(t1)
    assert "id='sec-belief'" in html_static and "Deliveries &amp; Propagated Caveats" in html_static
    assert "n_34" in html_static, "full belief JSON in <details> must not be truncated at 4000 chars"
    assert "id='sec-graph'" in html_static and "RDF Relationship: 1" in html_static
    assert "T002: Moonshot Screening (unbuilt)" in html_static

    server = D.create_server(t1, port=0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/?exp=T002_moonshot_screening_and_paired_ci", timeout=5) as resp:
            assert resp.status == 200
            assert "btn-init-build" in resp.read().decode("utf-8")
        with pytest.raises(urllib.error.HTTPError) as exc_404:
            urllib.request.urlopen(f"{base}/?exp=unknown_tutorial", timeout=5)
        assert exc_404.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=2)


def test_native_matrix_stage_progress_bar_eta_rules_sim_gallery_and_style_invariants(tmp_path):
    camp = tmp_path / "cry1_campaign"
    sub_exp = camp / "stage1_holo"
    (sub_exp / "results").mkdir(parents=True)
    (sub_exp / "data").mkdir(parents=True)
    (sub_exp / "figures" / "claims").mkdir(parents=True)
    (sub_exp / "context.toml").write_text(
        '[project]\nname = "stage1_holo"\n\n[[relationships]]\nid = "S1_F1"\n'
    )
    (sub_exp / "results" / "claims.json").write_text(
        json.dumps({
            "project": "stage1_holo",
            "verdicts": {"agrees": 1},
            "relationships": [{"id": "S1_F1", "verdict": "agrees"}],
        })
    )
    (sub_exp / "data" / "water_f1.csv").write_text("target,f1\ncry1_an139,0.86\ncry2_7v8z,0.84\n")
    # Claim figure (must NOT duplicate in sim gallery) + simulation figure with .commentary.md
    (sub_exp / "figures" / "claims" / "S1_F1.png").write_bytes(_PNG_1X1)
    (sub_exp / "figures" / "sphere_fill_trace.png").write_bytes(_PNG_1X1)
    (sub_exp / "figures" / "sphere_fill_trace.commentary.md").write_text(
        "# Sphere Fill Trace\n\nThe FAD pocket sphere fills to 9 waters and stays stable across 22.5 ns.\n"
    )

    # Stage 2 receipts: 2 finished tasks (120 s, 180 s), 2 remaining out of 4, 1 running marker, concurrency=2
    rdir = camp / "work" / "stage2_rex"
    rdir.mkdir(parents=True)
    (rdir / "task_00.receipt.json").write_text(json.dumps({"wall_seconds": 120.0}))
    (rdir / "task_01.receipt.json").write_text(json.dumps({"wall_seconds": 180.0}))
    (rdir / "task_02.running").write_text("running\n")

    # Stage 3 running marker with ZERO finished receipts -> must report no ETA, never guess a time
    s3dir = camp / "work" / "stage3_mace"
    s3dir.mkdir(parents=True)
    (s3dir / "worker_0.running").write_text("running\n")

    stages_toml = camp / "stages.toml"
    stages_toml.write_text(
        '[campaign]\n'
        'title = "CRY1 and CRY2 FAD-Pocket GCMC Campaign"\n'
        'summary = "Track every stage, percent completion, start trigger, and measured ETA."\n\n'
        '[[stages]]\n'
        'id = "s01_holo"\n'
        'label = "Stage 1: Holo Crystal GCMC and F1"\n'
        'outputs = ["stage1_holo/results/claims.json"]\n'
        'experiment = "stage1_holo"\n'
        'results_csv = "stage1_holo/data/water_f1.csv"\n'
        'purpose = "Restrained permeable GCMC on holo crystal ligands with Chodera equilibration."\n\n'
        '[[stages]]\n'
        'id = "s02_rex"\n'
        'label = "Stage 2: 36-Window GCI Titrations"\n'
        'total_tasks = 4\n'
        'concurrency = 2\n'
        'unit = "titration tasks"\n'
        'task_receipts_glob = "work/stage2_rex/*.receipt.json"\n'
        'running_glob = "work/stage2_rex/*.running"\n'
        'purpose = "Coupled replica-exchange titrations comparing permeable and non-permeable spheres."\n\n'
        '[[stages]]\n'
        'id = "s03_mace"\n'
        'label = "Stage 3: MACE-POLAR and UMA Energies"\n'
        'total_tasks = 6\n'
        'task_receipts_glob = "work/stage3_mace/*.receipt.json"\n'
        'running_glob = "work/stage3_mace/*.running"\n'
        'planned_budget = "16.0 GPU-h"\n'
        'purpose = "Leave-one-water-out and leave-one-residue-out interaction energies."\n\n'
        '[[stages]]\n'
        'id = "s04_screen"\n'
        'label = "Stage 4: Exhaustive FAD Top-10 Selection"\n'
        'total_tasks = 4\n'
        'when_start = "After Stage 3 MACE and UMA energies finish"\n'
        'planned_budget = "91.0 GPU-h"\n'
        'purpose = "Select Top 10 network-compatible, water-mimicking, and labile-displacing ITBM leads."\n'
    )

    # 1. Exact ETA math check at fixed epoch
    fixed_now = 1_800_000_000.0
    sdoc = D.load_stage_progress(camp, now=fixed_now)
    assert sdoc is not None
    by_id = {s["id"]: s for s in sdoc["stages"]}
    assert by_id["s01_holo"]["state"] == "done" and by_id["s01_holo"]["pct"] == 100.0
    assert by_id["s02_rex"]["state"] == "running" and by_id["s02_rex"]["pct"] == pytest.approx(50.0)
    # 2 remaining tasks at mean 150 s across 2 slots -> makespan 150 s
    assert by_id["s02_rex"]["eta"]["eta_epoch"] == pytest.approx(fixed_now + 150.0)
    assert by_id["s03_mace"]["state"] == "running" and by_id["s03_mace"]["eta"]["eta_epoch"] is None
    assert "no ETA: no finished task to measure" in by_id["s03_mace"]["eta"]["reason"]
    assert by_id["s04_screen"]["state"] == "not started" and by_id["s04_screen"]["pct"] == 0.0

    # 2. Pre-claims campaign build succeeds when stages.toml exists (and empty dir without stages still fails)
    out_html = D.build(camp)
    text = out_html.read_text()
    # Overall progress: (1 + 2 + 0 + 0) / (1 + 4 + 6 + 4) = 3 / 15 = 20.0%
    assert "20.0% COMPLETE" in text
    assert "id='sec-stages'" in text and "id='sec-sim-results'" in text
    assert text.index("id='sec-stages'") < text.index("id='sec-sim-results'") < text.index("id='sec-mcp'")
    assert "Measured 150.0 s/task over 2 finished titration tasks" in text
    assert "Starts: After Stage 3 MACE and UMA energies finish" in text
    assert "planned budget: 16.0 GPU-h" in text
    assert "The FAD pocket sphere fills to 9 waters and stays stable across 22.5 ns." in text
    assert "2 rows (water_f1.csv)" in text
    assert text.count("data:image/png;base64,") == 1, "only non-claim simulation figure is shown in sim gallery"

    # 3. Visual style guard: stage state CSS must NEVER use verdict tokens (--ok, --bad, --unv)
    stage_css_lines = [
        ln for ln in D._CSS.splitlines()
        if ln.startswith((".stage-", ".st-", ".pbar", ".sim-"))
    ]
    assert stage_css_lines
    joined_stage_css = "\n".join(stage_css_lines)
    for forbidden in ("var(--ok)", "var(--bad)", "var(--unv)"):
        assert forbidden not in joined_stage_css, f"stage chrome used verdict colour {forbidden}"

    # 4. Live HTTP server serves /figures/sim/0.png with ETag + 304 and rejects invalid indices
    server = D.create_server(camp, port=0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            live_body = resp.read().decode("utf-8")
            assert "/figures/sim/0.png?v=" in live_body
        with urllib.request.urlopen(f"{base}/figures/sim/0.png", timeout=5) as resp:
            assert resp.status == 200
            etag = resp.headers.get("ETag")
            assert etag and resp.read() == _PNG_1X1
        req_304 = urllib.request.Request(f"{base}/figures/sim/0.png", headers={"If-None-Match": etag})
        with pytest.raises(urllib.error.HTTPError) as exc_304:
            urllib.request.urlopen(req_304, timeout=5)
        assert exc_304.value.code == 304
        for bad_sim in ("/figures/sim/99.png", "/figures/sim/..%2Fstages.toml"):
            with pytest.raises(urllib.error.HTTPError) as exc_404:
                urllib.request.urlopen(f"{base}{bad_sim}", timeout=5)
            assert exc_404.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=2)


def test_dashboard_renders_interactive_svg_belief_and_caveat_graph(tmp_path):
    root = _fixture(tmp_path, with_figures=True)
    belief = {
        "nodes": [
            {"id": "fair_ref", "kind": "reference", "label": "Uniform 6-sided die reference"},
            {"id": "die_C_fair", "kind": "condition", "label": "die_C unbiased on felt"},
            {"id": "screen_set", "kind": "method", "label": "10-dice screening protocol"},
            {"id": "ctl_check", "kind": "condition", "label": "die_A control unbiased"},
        ],
        "claims": [
            {
                "subject": "screen_set",
                "predicate": "depends_on",
                "object": "die_C_fair",
                "status": "falsified",
                "evidence": "claimed 3.5 outside [3.917, 4.177]",
                "recomputed_from": "D1_die_C_is_fair",
            },
            {
                "subject": "die_C_fair",
                "predicate": "is_validated_against",
                "object": "fair_ref",
                "status": "assumed",
                "evidence": "",
                "recomputed_from": "",
            },
            {
                "subject": "ctl_check",
                "predicate": "is_precondition_of",
                "object": "screen_set",
                "status": "measured",
                "evidence": "control holds",
                "recomputed_from": "CTL1_fair_control_CONTROL",
            },
        ],
        "rests_on": {
            "certified_shortlist": ["screen_set"],
        },
        "caveats": [
            {
                "artefact": "certified_shortlist",
                "rests_on": ["screen_set"],
                "claim": "screen_set --depends_on--> die_C_fair",
                "status": "falsified",
                "recomputed_from": "D1_die_C_is_fair",
                "why": "tested and falsified",
            }
        ],
    }
    (root / "results" / "belief.json").write_text(json.dumps(belief))
    text = D.build(root).read_text()

    # 1. SVG directed belief graph and interactive controls are rendered
    assert "id='belief-graph-svg'" in text
    assert "id='belief-filter-bar'" in text
    assert "id='belief-inspector'" in text
    assert "BELIEF GRAPH: 4N / 3E" in text
    assert text.index("id='sec-claims'") < text.index("id='sec-belief'") < text.index("id='claim-D1_die_C_is_fair'")

    # 2. All 4 nodes + 1 delivered artefact + 3 claim edges + 1 rests_on edge appear with exact anchors & status colours
    for nid in ("fair_ref", "die_C_fair", "screen_set", "ctl_check", "certified_shortlist"):
        assert f"data-nid='{nid}'" in text
    assert "data-pred='depends_on'" in text and "data-anchor='claim-D1_die_C_is_fair'" in text
    assert "data-pred='is_precondition_of'" in text and "data-anchor='claim-CTL1_fair_control_CONTROL'" in text
    assert "data-pred='rests_on'" in text
    assert "1 falsified, 0 open caveat(s)" in text

    # 3. Belief chrome CSS never uses verdict colours; no em dashes
    belief_css_lines = [ln for ln in D._CSS.splitlines() if ln.startswith(".belief-")]
    assert belief_css_lines
    for forbidden in ("var(--ok)", "var(--bad)", "var(--unv)"):
        assert forbidden not in "\n".join(belief_css_lines)
    assert "\u2014" not in D._render_belief_section(belief, {"D1_die_C_is_fair": "claim-D1_die_C_is_fair"})
    assert "&mdash;" not in D._render_belief_section(belief, {"D1_die_C_is_fair": "claim-D1_die_C_is_fair"})

    # 4. Negative / empty-belief guard: without belief.json, zero belief SVG is emitted
    (root / "results" / "belief.json").unlink()
    clean_text = D.build(root).read_text()
    assert "id='belief-graph-svg'" not in clean_text
    assert "id='sec-belief'" not in clean_text


def test_sim_results_latest_6h_recency_window_adds_fresh_and_expires_after_6h(tmp_path):
    for sub in ("camp", "fresh_exp", "stale_exp"):
        (tmp_path / sub).mkdir()
    camp = _fixture(tmp_path / "camp", with_figures=False)
    fresh_exp = _fixture(tmp_path / "fresh_exp", with_figures=False)
    stale_exp = _fixture(tmp_path / "stale_exp", with_figures=False)

    now = 1_800_000_000.0
    os.utime(fresh_exp / "results" / "claims.json", (now - 600, now - 600))         # 10 min old (< 6h)
    os.utime(stale_exp / "results" / "claims.json", (now - 7 * 3600, now - 7 * 3600))  # 7 h old (> 6h)

    (camp / "stages.toml").write_text(
        f'[[stages]]\nid = "s_stale"\nlabel = "Stale Stage"\nexperiment = "{stale_exp}"\n\n'
        f'[[stages]]\nid = "s_fresh"\nlabel = "Fresh Stage"\nexperiment = "{fresh_exp}"\n'
    )
    sdoc = D.load_stage_progress(camp, now=now)
    sec_html = D._render_sim_results_section(camp, sdoc, inline_figures=True, now=now)
    assert "id='latest-6h-panel'" in sec_html
    assert "1 active item(s)" in sec_html
    # Fresh (<6h) experiment is in #latest-6h-list and leads the table by recency; 7h-old experiment is aged out of #latest-6h-list
    latest_block = sec_html.split("</table>")[0].split("id='latest-6h-list'")[1].split("</ul>")[0]
    assert "fresh_exp" in latest_block
    assert "stale_exp" not in latest_block
    assert sec_html.index("<td><code>fresh_exp</code>") < sec_html.index("<td><code>stale_exp</code>")


def test_pyproject_declares_claimcheck_dashboard_cli():
    import tomllib

    repo = Path(__file__).resolve().parents[1]
    scripts = tomllib.loads((repo / "pyproject.toml").read_text())["project"]["scripts"]
    assert scripts.get("claimcheck-dashboard") == "claimcheck.dashboard:main"
    assert (repo / "LICENSE").is_file()


def test_multi_experiment_campaign_dashboard_builds_index_and_subpages(tmp_path):
    for sub in ("exp_alpha", "exp_beta", "empty_dir"):
        (tmp_path / sub).mkdir()
    exp_a = _fixture(tmp_path / "exp_alpha", with_figures=True)
    exp_b = _fixture(tmp_path / "exp_beta", with_figures=False)
    (exp_a / "results" / "graph.ttl").write_text("# rdf graph\n")

    with pytest.raises(FileNotFoundError):
        D.build_multi([tmp_path / "empty_dir"], tmp_path / "bad_site")

    site_dir = tmp_path / "campaign_site"
    rc = D.main([
        "--multi",
        str(exp_a),
        str(exp_b),
        "--out",
        str(site_dir),
        "--title",
        "Phosphor Campaign Board",
    ])
    assert rc == 0
    idx = site_dir / "index.html"
    assert idx.is_file()
    assert (site_dir / "exp_alpha.html").is_file()
    assert (site_dir / "exp_beta.html").is_file()

    text = idx.read_text(encoding="utf-8")
    assert "Phosphor Campaign Board" in text
    assert "EXPERIMENTS: 2" in text
    assert "IN CORPUS: 1/2" in text
    assert "exp_alpha.html" in text and "exp_beta.html" in text
    assert "\u2014" not in text


def test_grading_recognizes_default_dashboard_and_refuses_unclaimed_dashboard(tmp_path):
    from _snakemake import snakemake_cmd, why_not
    from claimcheck import grading

    sm = snakemake_cmd()
    if sm is None:
        pytest.skip(why_not())

    repo = Path(__file__).resolve().parents[1]
    proj = tmp_path / "default_dash_proj"
    proj.mkdir(parents=True)
    (proj / "context.toml").write_text(
        '[project]\nname = "default_dash"\n\n'
        '[[datasets]]\nid = "d"\norigin = "computed"\nlevel = "toy"\nfiles = ["data/d.csv"]\n\n'
        '[[variables]]\ndataset = "d"\nname = "u"\nunit = "1"\n\n'
        '[[variables]]\ndataset = "d"\nname = "x"\nunit = "1"\n\n'
        '[[relationships]]\nid = "K1"\nx = "d.x"\ny = "d.x"\nkind = "value"\n'
        'method = "binomial_count"\nclaimed_range = [0.5, 1.0]\nresampling_unit = "u"\n'
    )
    (proj / "Snakefile").write_text(
        f'import sys\nsys.path.insert(0, {str(repo)!r})\n'
        'from claimcheck.workflow import RULES\ninclude: RULES\n\n'
        'rule all:\n    input: "results/claims.json", "results/croissant.json"\n\n'
        'rule make_data:\n    output: "data/d.csv"\n'
        '    shell: "printf \'u,x\\\\nu1,1\\\\nu2,1\\\\nu3,1\\\\nu4,1\\\\nu5,1\\\\nu6,1\\\\nu7,1\\\\nu8,1\\\\n\' > {output}"\n'
    )
    r = subprocess.run(
        [*sm, "-c1"],
        cwd=str(proj),
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(repo), "CLAIMCHECK_OPEN_DASHBOARD": "0"},
    )
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
    assert (proj / "results" / "dashboard.html").is_file()

    graded = grading.grade_all(proj)
    assert graded["results/dashboard.html"].grade == "EXECUTED"
    assert graded["results/dashboard.html"].quotable is True
    assert graded["results/proposals.json"].quotable is True
    assert grading.main([str(proj), "--check"]) == 0

    # Two-sided negative check: a stray results/dashboard.html in a workflow that never ran claimcheck.dashboard stays NONE.
    plain = tmp_path / "plain_proj"
    (plain / "results").mkdir(parents=True)
    (plain / "context.toml").write_text('[project]\nname = "plain"\n')
    (plain / "Snakefile").write_text(
        'rule all:\n    input: "results/out.txt"\n'
        'rule make_out:\n    output: "results/out.txt"\n    shell: "echo ok > {output}"\n'
    )
    r2 = subprocess.run([*sm, "-c1"], cwd=str(plain), capture_output=True, text=True)
    assert r2.returncode == 0
    (plain / "results" / "dashboard.html").write_text("<html>stray</html>\n")
    g_stray = grading.grade(plain, "results/dashboard.html")
    assert (g_stray.grade, g_stray.quotable) == ("NONE", False)


def test_dashboard_renders_live_belief_before_belief_json_and_derives_provenance_when_empty(tmp_path):
    # 1. Explicit [belief] in context.toml renders SVG immediately even before results/belief.json exists
    live_proj = tmp_path / "live_belief_proj"
    live_proj.mkdir()
    _fixture(live_proj, with_figures=False)
    (live_proj / "context.toml").write_text(
        '[project]\nname = "dice_demo"\n\n'
        '[belief.rests_on]\n'
        'final_shortlist = "dice_screen"\n\n'
        '[[belief.nodes]]\n'
        'id = "fair_null"\nkind = "condition"\nlabel = "die_C fair null"\n\n'
        '[[belief.nodes]]\n'
        'id = "dice_screen"\nkind = "method"\nlabel = "10-dice screen"\n\n'
        '[[belief.claims]]\n'
        'subject = "dice_screen"\n'
        'predicate = "depends_on"\n'
        'object = "fair_null"\n'
        'tested_by = "D1_die_C_is_fair"\n'
    )
    assert not (live_proj / "results" / "belief.json").exists()
    html_live = D.build(live_proj).read_text(encoding="utf-8")
    assert "id='belief-graph-svg'" in html_live
    assert "xmlns='http://www.w3.org/2000/svg'" in html_live
    assert "width='1160'" in html_live
    assert "data-nid='dice_screen'" in html_live and "data-nid='final_shortlist'" in html_live
    assert "1 falsified, 0 open caveat(s)" in html_live

    # 2. Project with empty 0-node results/belief.json (no [belief] table) derives an interactive SVG provenance graph
    auto_proj = tmp_path / "auto_prov_proj"
    auto_proj.mkdir()
    _fixture(auto_proj, with_figures=False)
    (auto_proj / "context.toml").write_text(
        '[project]\nname = "dice_demo"\n\n'
        '[[datasets]]\nid = "die_C"\norigin = "computed"\nlevel = "toy"\nfiles = ["data/c.csv"]\n\n'
        '[[datasets]]\nid = "die_A"\norigin = "computed"\nlevel = "toy"\nfiles = ["data/a.csv"]\n'
    )
    (auto_proj / "results" / "belief.json").write_text(json.dumps({"nodes": [], "claims": []}))
    html_auto = D.build(auto_proj).read_text(encoding="utf-8")
    assert "id='belief-graph-svg'" in html_auto
    assert "auto-derived from context.toml + results/claims.json" in html_auto
    assert "data-nid='D1_die_C_is_fair'" in html_auto
    assert "data-nid='dice_demo_verdicts'" in html_auto
    assert "BELIEF GRAPH: 0N / 0E" not in html_auto

    # 3. Starter project with context.toml and 0 adjudicated claims renders starter belief SVG
    starter = tmp_path / "starter_proj"
    (starter / "results").mkdir(parents=True)
    (starter / "context.toml").write_text('[project]\nname = "t001_starter"\n')
    (starter / "results" / "claims.json").write_text(json.dumps({"project": "t001_starter", "relationships": []}))
    html_starter = D.build(starter).read_text(encoding="utf-8")
    assert "id='belief-graph-svg'" in html_starter
    assert "awaiting first adjudicated claim" in html_starter






