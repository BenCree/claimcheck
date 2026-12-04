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

