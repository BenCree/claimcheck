"""Build a self-contained phosphor-box HTML dashboard for one claimcheck experiment.

    python -m claimcheck.dashboard <experiment-dir> [output.html] [--open]
    python -m claimcheck.dashboard <experiment-dir> --serve [--port 8765] [--open]

Reads only files claimcheck already wrote (`results/claims.json`, `figures/claims/`,
and optional `results/belief.json` / `results/proposals.json`). Every claim is shown
in a 2-column signature card pairing its data figure (left) with a precision SVG
Confidence Interval (CI) & Referee Verdict diagram (right).

Needs only the Python standard library; static builds base64-inline PNG figures so a
single HTML file survives copying to another machine, while `--serve` streams PNGs
lazily with ETag/304 caching and survives mid-pipeline Snakemake rebuilds gracefully.
"""
from __future__ import annotations

import argparse
import base64
import functools
import gzip
import html
import http.server
import json
import math
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import threading
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Any

from claimcheck._io import atomic_write_text

#: Control and known-answer markers: rendered with neutral --ctl colour rather than result colour.
_CONTROL_RE = re.compile(r"(?:^|_)(?:CONTROL|KNOWN_ANSWER|BASELINE|DEGENERATE)(?:$|_)", re.I)

#: Bounded cache for base64-encoded PNG strings keyed by (resolved_path, mtime_ns, size).
_PNG_B64_CACHE: dict[tuple[str, int, int], str] = {}
_PNG_B64_CACHE_LOCK = threading.Lock()
_PNG_B64_CACHE_MAX = 256

#: Crisp dark phosphor-box palette and square layout (no CRT scanlines, high-legibility text).
_CSS = """
:root{
--bg:#050a06;--fg:#d8ffe4;--mut:#84b895;--line:#144926;--card:#07140b;--panel:#040c06;
--ok:#2be86b;--bad:#ff4d4d;--unv:#fab219;--unv-mut:#8aa894;--accent:#3bff6e;--warn:#fab219;
--ctl:#7b9387;--glow:0 0 8px rgba(59,255,110,.28);color-scheme:dark;}
*{box-sizing:border-box;border-radius:0}
body{margin:0;background:var(--bg);color:var(--fg);
font:14px/1.58 "JetBrains Mono","Share Tech Mono","Liberation Mono","Courier New",ui-monospace,monospace;
font-variant-numeric:tabular-nums}
.wrap{max-width:1520px;margin:0 auto;padding:22px 18px 80px}
h1{font-family:"VT323","Share Tech Mono",ui-monospace,monospace;
font-size:32px;margin:0 0 4px;font-weight:400;letter-spacing:.06em;
text-transform:uppercase;color:var(--accent);text-shadow:var(--glow);line-height:1.1}
h1::before{content:"> "}
h2{font-family:"VT323","Share Tech Mono",ui-monospace,monospace;
font-size:22px;margin:28px 0 10px;font-weight:400;letter-spacing:.09em;
text-transform:uppercase;color:var(--accent);
border-bottom:1px solid var(--line);padding-bottom:4px}
h2::before{content:"// "}
.sub{color:var(--mut);font-size:13px;margin:2px 0 10px}
.meta{display:flex;flex-wrap:wrap;gap:10px;margin:10px 0 18px;font-size:12.5px;color:var(--mut)}
.meta span{border:1px solid var(--line);padding:4px 10px;background:var(--card);font-weight:600}
.banner-live{border:1px solid var(--warn);background:#1b1404;color:#ffe29a;padding:10px 14px;
margin:0 0 16px;font-weight:700;letter-spacing:.04em}
.card{background:var(--card);border:1px solid var(--line);padding:14px 16px;margin-bottom:16px}
.card-head{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;
border-bottom:1px solid var(--line);padding-bottom:10px;margin-bottom:12px}
.card-title-wrap{display:flex;flex-wrap:wrap;align-items:baseline;gap:10px;min-width:0;flex:1}
.status-dot{display:inline-block;font-size:15px;line-height:1;flex-shrink:0}
.dot-agrees{color:var(--ok);text-shadow:0 0 8px rgba(43,232,107,.6)}
.dot-refuted{color:var(--bad);text-shadow:0 0 8px rgba(255,77,77,.6)}
.dot-unverifiable{color:var(--unv);text-shadow:0 0 6px rgba(250,178,25,.45)}
.dot-ctl{color:var(--ctl)}
.cid{font-size:15px;font-weight:700;color:var(--accent);letter-spacing:.02em}
.claim-stmt{color:var(--fg);font-size:13.5px}
.badge{display:inline-block;padding:3px 9px;font-size:12px;font-weight:700;letter-spacing:.08em;
text-transform:uppercase;border:1px solid currentColor;background:var(--panel);white-space:nowrap}
.v-agrees{color:var(--ok)}
.v-refuted{color:var(--bad)}
.v-unverifiable{color:var(--unv)}
.v-ctl{color:var(--ctl)}
.card-grid{display:grid;grid-template-columns:minmax(340px,1fr) minmax(360px,1.08fr);gap:16px;align-items:stretch}
@media(max-width:960px){.card-grid{grid-template-columns:1fr}}
.fig-panel,.ci-panel{background:var(--panel);border:1px solid var(--line);padding:10px 12px;
display:flex;flex-direction:column;gap:8px}
.panel-kicker{display:flex;justify-content:space-between;align-items:center;gap:8px;
font-size:11px;font-weight:700;letter-spacing:.09em;text-transform:uppercase;color:var(--mut);
border-bottom:1px solid var(--line);padding-bottom:5px}
.figbox{background:#ffffff;border:1px solid var(--line);padding:6px}
.figbox img{display:block;width:100%;height:auto}
.nofig{border:1px dashed var(--line);padding:18px;color:var(--mut);font-size:13px;background:#030804}
.ci-svg-wrap{background:#030804;border:1px solid var(--line);padding:6px 8px}
.ci-svg{display:block;width:100%;height:auto}
.ci-ruling{border-left:3px solid var(--accent);background:#061209;padding:6px 10px;
font-size:12.5px;color:var(--fg)}
.ci-ruling-agrees{border-left-color:var(--ok)}
.ci-ruling-refuted{border-left-color:var(--bad)}
.ci-ruling-unverifiable{border-left-color:var(--unv)}
.ci-ruling-ctl{border-left-color:var(--ctl)}
.ci-metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}
@media(max-width:640px){.ci-metrics{grid-template-columns:repeat(2,minmax(0,1fr))}}
.ci-metric{border:1px solid var(--line);background:#050e08;padding:6px 8px}
.ci-metric-k{font-size:10.5px;text-transform:uppercase;letter-spacing:.07em;color:var(--mut);margin-bottom:2px}
.ci-metric-v{font-size:12.5px;font-weight:700;color:var(--fg);word-break:break-word}
.ci-details{border-top:1px solid var(--line);padding-top:6px;margin-top:auto;font-size:12.5px}
.ci-details summary{cursor:pointer;color:var(--mut);font-size:12px;user-select:none}
.ci-details summary:hover{color:var(--accent)}
.commentary{margin-top:4px;padding-top:6px;border-top:1px solid var(--line);color:var(--mut);
font-size:12px;line-height:1.5;white-space:pre-wrap}
.commentary-prov{margin-top:4px;font-size:11.5px;color:#6ca07d}
.how-grid{display:grid;grid-template-columns:repeat(3,minmax(220px,1fr));gap:12px;margin:8px 0 10px}
@media(max-width:900px){.how-grid{grid-template-columns:1fr}}
.how-box{background:var(--panel);border:1px solid var(--line);padding:10px 12px}
.how-box-title{font-size:12.5px;font-weight:700;margin-bottom:6px;display:flex;align-items:center;gap:7px}
.table-wrap{width:100%;overflow-x:auto;-webkit-overflow-scrolling:touch;margin:8px 0 18px}
.table-wrap table{margin:0}
table{width:100%;border-collapse:collapse;font-size:12.5px;margin:8px 0 18px;background:var(--card)}
th,td{border:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:middle}
th{color:var(--mut);text-transform:uppercase;font-size:11px;letter-spacing:.08em;background:var(--panel)}
.mini-ci-svg{display:block;width:180px;height:28px}
a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline}
.tut-nav{display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:8px 12px;margin:0 0 14px;
background:var(--card);border:1px solid var(--line);font-size:12.5px}
.tut-link{padding:3px 9px;border:1px solid var(--line);background:var(--panel);color:var(--fg);white-space:nowrap}
.tut-link:hover{border-color:var(--accent);text-decoration:none}
.tut-active{border-color:var(--accent);color:var(--accent);font-weight:700;box-shadow:var(--glow)}
.kv{display:grid;grid-template-columns:135px 1fr;gap:4px 10px;font-size:12.5px;margin:6px 0 4px}
@media(max-width:640px){.kv{grid-template-columns:1fr}}
.kv dt{color:var(--mut)}
.kv dd{margin:0;word-break:break-word;color:var(--fg)}
.llm-grid{display:grid;grid-template-columns:repeat(4,minmax(160px,1fr));gap:10px;margin:8px 0}
@media(max-width:900px){.llm-grid{grid-template-columns:1fr}}
input,select,textarea,button{font:inherit;background:#030704;color:var(--fg);border:1px solid var(--line);padding:6px 8px;width:100%}
button{cursor:pointer;width:auto;padding:6px 14px;border-color:var(--accent);color:var(--accent);
font-weight:700;text-transform:uppercase;letter-spacing:.08em}
button:hover{background:#0b2413}
label{display:block;font-size:11.5px;color:var(--mut);text-transform:uppercase;letter-spacing:.08em;margin-bottom:3px}
""".strip()


def _is_control(row: dict[str, Any]) -> bool:
    cid = str(row.get("id", ""))
    src = str((row.get("evidence") or {}).get("source", ""))
    return bool(_CONTROL_RE.search(cid)) or src.lower().startswith(
        ("control:", "known answer:", "random control:")
    )


def _finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, str):
        try:
            f = float(val.strip())
        except ValueError:
            return None
        return f if math.isfinite(f) else None
    return None


def _parse_range_bounds(rng: Any) -> tuple[float | None, float | None, bool, bool]:
    """Return (lo_finite, hi_finite, lo_is_open, hi_is_open) for a 2-element claimed_range."""
    if not isinstance(rng, (list, tuple)) or len(rng) != 2:
        return None, None, False, False

    def _side(raw: Any) -> tuple[float | None, bool]:
        if raw is None:
            return None, True
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            f = float(raw)
            if math.isinf(f) or math.isnan(f):
                return None, True
            return f, False
        s = str(raw).strip().lower()
        if s in ("", "open", "none", "inf", "+inf", "-inf", "infinity", "-infinity", "+infinity"):
            return None, True
        try:
            f = float(s)
        except ValueError:
            return None, True
        return (f, False) if math.isfinite(f) else (None, True)

    lo_f, lo_open = _side(rng[0])
    hi_f, hi_open = _side(rng[1])
    return lo_f, hi_f, lo_open, hi_open


def _fmt_num(val: Any) -> str:
    if val is None:
        return "-"
    if isinstance(val, (list, tuple)):
        parts: list[str] = []
        for x in val:
            if x is None:
                parts.append("open")
            elif isinstance(x, (int, float)) and not isinstance(x, bool):
                if math.isinf(x):
                    parts.append("-inf" if x < 0 else "+inf")
                else:
                    parts.append(f"{x:g}")
            else:
                parts.append(str(x))
        return "[" + ", ".join(parts) + "]"
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, float):
        if math.isnan(val):
            return "NaN"
        if math.isinf(val):
            return "-inf" if val < 0 else "+inf"
        return f"{val:.4g}" if abs(val) < 1e-3 and val != 0 else f"{val:.3f}"
    return str(val)


def _fmt_tick(val: float) -> str:
    if abs(val) < 1e-12:
        return "0"
    if abs(val) >= 1000 or (0 < abs(val) < 1e-2):
        return f"{val:.3g}"
    return f"{val:.3g}" if abs(val - round(val, 2)) < 1e-9 else f"{val:.3f}".rstrip("0").rstrip(".")


def _badge_class(row: dict[str, Any]) -> str:
    if _is_control(row):
        return "v-ctl"
    v = row.get("verdict", "")
    if v == "agrees":
        return "v-agrees"
    if v == "refuted":
        return "v-refuted"
    return "v-unverifiable"


def _badge_label(row: dict[str, Any]) -> str:
    verdict = str(row.get("verdict", "unverifiable")).upper()
    if _is_control(row):
        return f"CONTROL \u00b7 {verdict}"
    return verdict


def _status_dot_html(row: dict[str, Any]) -> str:
    if _is_control(row):
        return "<span class='status-dot dot-ctl' title='Control / known-answer claim'>&#9670;</span>"
    v = str(row.get("verdict", "unverifiable"))
    if v == "agrees":
        return "<span class='status-dot dot-agrees' title='Agrees with prediction'>&#9679;</span>"
    if v == "refuted":
        return "<span class='status-dot dot-refuted' title='Refuted by 95% CI'>&#9679;</span>"
    return "<span class='status-dot dot-unverifiable' title='Unverifiable / inconclusive'>&#9680;</span>"


def _claim_statement(row: dict[str, Any]) -> str:
    src = " ".join(str((row.get("evidence") or {}).get("source", "")).split())
    if src:
        return src
    x = str(row.get("x") or "").strip()
    y = str(row.get("y") or "").strip()
    if x and y and x != y:
        return f"{y} ~ {x}"
    return y or x or str(row.get("method") or "")


def _visual_palette(row: dict[str, Any]) -> tuple[str, str, str, str]:
    """Return (dot_hex, box_fill_rgba, dot_class, ruling_class) for a claim row."""
    if _is_control(row):
        return "#9ad0b2", "rgba(123,147,135,0.22)", "ci-dot-ctl", "ci-ruling-ctl"
    v = str(row.get("verdict", "unverifiable"))
    if v == "agrees":
        return "#2be86b", "rgba(43,232,107,0.18)", "ci-dot-agrees", "ci-ruling-agrees"
    if v == "refuted":
        return "#ff4d4d", "rgba(255,77,77,0.18)", "ci-dot-refuted", "ci-ruling-refuted"
    return "#fab219", "rgba(250,178,25,0.18)", "ci-dot-unverifiable", "ci-ruling-unverifiable"


def _plain_ruling(row: dict[str, Any]) -> str:
    """1-line plain-English referee explanation of why the CI/criteria produced the verdict."""
    verdict = str(row.get("verdict", "unverifiable"))
    why = str(row.get("why") or "")
    unit = str(row.get("resampling_unit") or "unit")
    unit_plural = unit if unit.endswith("s") else f"{unit}s"
    is_ctl = _is_control(row)
    prefix = "Control check: " if is_ctl else ""

    if row.get("spec_error"):
        return f"{prefix}Specification error in context.toml -> fix `{row.get('spec_error_key', 'column')}` before adjudicating"

    if row.get("method") == "pool_check" or (row.get("ci_lo") is None and row.get("pool_criteria")):
        if verdict == "agrees":
            return f"{prefix}Equal-variance & protocol criteria pass -> pooling across groups is justified"
        if verdict == "refuted":
            return f"{prefix}Group variances or protocols differ -> do not pool; stratify by condition"
        return f"{prefix}No criterion failed, but too few groups/replicates to confirm equal variance"

    if _finite_float(row.get("ci_lo")) is None or _finite_float(row.get("ci_hi")) is None:
        return f"{prefix}No 95% CI could be computed -> need >= 3 independent {unit_plural} and valid numeric rows"

    has_range = row.get("claimed_range") is not None
    if verdict == "agrees":
        if has_range:
            return f"{prefix}Entire 95% CI sits inside predicted zone -> supported"
        return f"{prefix}Prediction sits inside 95% CI -> supported"
    if verdict == "refuted":
        if has_range:
            return f"{prefix}95% CI falls outside predicted zone -> refuted"
        return f"{prefix}Entire 95% CI misses prediction -> refuted"
    if "wide" in why.lower() or "discriminating" in why.lower():
        return f"{prefix}95% CI is too wide to discriminate -> collect more {unit_plural}"
    return f"{prefix}95% CI straddles boundary / too wide -> collect more {unit_plural}"


def _compute_domain(
    row: dict[str, Any],
) -> tuple[float, float, float | None, float | None, bool, bool] | None:
    """Compute (dom_lo, dom_hi, range_lo, range_hi, lo_open, hi_open) with 18% margin."""
    ci_lo = _finite_float(row.get("ci_lo"))
    ci_hi = _finite_float(row.get("ci_hi"))
    est = _finite_float(row.get("estimate"))
    if ci_lo is None or ci_hi is None:
        return None
    rng = row.get("claimed_range")
    r_lo, r_hi, lo_open, hi_open = _parse_range_bounds(rng)
    claimed = _finite_float(row.get("claimed")) if rng is None else None

    pts = [p for p in (ci_lo, ci_hi, est, claimed, r_lo, r_hi) if p is not None]
    if not pts:
        return None
    raw_min = min(pts)
    raw_max = max(pts)
    span = raw_max - raw_min
    pad = max(abs(raw_min) * 0.18, 0.1) if span < 1e-12 else span * 0.18
    return raw_min - pad, raw_max + pad, r_lo, r_hi, lo_open, hi_open


def _render_pool_check_svg(row: dict[str, Any]) -> str:
    """Render deterministic criterion boxes with green/red/muted dots for `pool_check` claims."""
    crit = row.get("pool_criteria") or {}
    verdict = str(row.get("verdict", "unverifiable"))
    dot_col, _, dot_cls, _ = _visual_palette(row)

    specs = [
        ("fmax", "Hartley F-max"),
        ("bf", "Brown-Forsythe"),
        ("protocol", "Protocol Homogeneity"),
    ]
    boxes_svg: list[str] = []
    for idx, (key, title) in enumerate(specs):
        bx = 14 + idx * 168
        bw = 156
        c = crit.get(key) if isinstance(crit, dict) else None
        res = str((c or {}).get("result", "not_computed"))
        informative = (c or {}).get("informative", True)
        if res == "pass" and informative is not False:
            c_col = "#2be86b"
            c_fill = "rgba(43,232,107,0.12)"
            status_txt = "PASS"
        elif res == "pass":
            c_col = "#fab219"
            c_fill = "rgba(250,178,25,0.12)"
            status_txt = "WEAK PASS"
        elif res == "fail":
            c_col = "#ff4d4d"
            c_fill = "rgba(255,77,77,0.14)"
            status_txt = "FAIL"
        else:
            c_col = "#8aa894"
            c_fill = "rgba(138,168,148,0.08)"
            status_txt = "UNCHECKED"

        detail = "not computed"
        if isinstance(c, dict):
            if key == "fmax" and c.get("variance_ratio") is not None and c.get("threshold") is not None:
                op = "<=" if res == "pass" else ">"
                detail = f"ratio {c['variance_ratio']:.3g} {op} {c['threshold']:.3g}"
            elif key == "bf" and c.get("p_value") is not None and c.get("threshold") is not None:
                op = ">" if res == "pass" else "<="
                detail = f"p={c['p_value']:.3g} {op} {c['threshold']:g}"
            elif key == "protocol" and c.get("n_distinct") is not None:
                n_d = int(c["n_distinct"])
                detail = f"{n_d} distinct value" + ("" if n_d == 1 else "s")
            elif c.get("reason"):
                detail = str(c["reason"])[:24]

        boxes_svg.append(
            f"<rect x='{bx}' y='12' width='{bw}' height='86' fill='{c_fill}' stroke='{c_col}' stroke-width='1.2'/>"
            f"<circle cx='{bx + 16}' cy='31' r='6' fill='{c_col}' class='ci-pool-criterion-dot'/>"
            f"<text x='{bx + 28}' y='35' fill='#d8ffe4' font-size='10.5' font-weight='700'>{html.escape(title)}</text>"
            f"<text x='{bx + 12}' y='58' fill='{c_col}' font-size='11' font-weight='700'>{status_txt}</text>"
            f"<text x='{bx + 12}' y='79' fill='#84b895' font-size='10'>{html.escape(detail)}</text>"
        )

    overall_map = {
        "agrees": "OVERALL POOL CHECK: PASS (EQUAL VARIANCES CONFIRMED)",
        "refuted": "OVERALL POOL CHECK: FAIL (DO NOT POOL ACROSS GROUPS)",
        "unverifiable": "OVERALL POOL CHECK: UNCONFIRMED (INSUFFICIENT DF / GROUPS)",
    }
    overall_txt = overall_map.get(verdict, f"OVERALL POOL CHECK: {verdict.upper()}")
    return (
        "<svg class='ci-svg ci-pool-svg' viewBox='0 0 520 156' role='img' "
        "aria-label='Deterministic pooling criteria diagram'>"
        + "".join(boxes_svg)
        + f"<rect x='14' y='110' width='492' height='34' fill='#06130a' stroke='{dot_col}' stroke-width='1.3'/>"
        f"<circle cx='34' cy='127' r='9.5' fill='{dot_col}' fill-opacity='0.22'/>"
        f"<circle cx='34' cy='127' r='5.5' fill='{dot_col}' class='ci-dot {dot_cls}'/>"
        f"<text x='50' y='131' fill='{dot_col}' font-size='11' font-weight='700'>{html.escape(overall_txt)}</text>"
        "</svg>"
    )


def _render_diagnostic_no_ci_svg(row: dict[str, Any]) -> str:
    """Render a clean diagnostic SVG box when no numeric CI exists (spec error / <3 units / empty)."""
    dot_col, _, dot_cls, _ = _visual_palette(row)
    title = "SPECIFICATION ERROR — NOT EVALUATED" if row.get("spec_error") else "NO 95% CONFIDENCE INTERVAL COMPUTED"
    why = " ".join(str(row.get("why") or "Insufficient independent units or missing values.").split())
    line1 = why[:68] + ("..." if len(why) > 68 else "")
    line2 = why[68:136] + ("..." if len(why) > 136 else "") if len(why) > 68 else ""
    est = _finite_float(row.get("estimate"))
    est_note = f"Point estimate: {_fmt_num(est)} (interval unavailable)" if est is not None else "Point estimate: unavailable"
    return (
        "<svg class='ci-svg ci-diag-svg' viewBox='0 0 520 156' role='img' "
        "aria-label='Diagnostic box: no confidence interval computed'>"
        f"<rect x='14' y='14' width='492' height='128' fill='#061109' stroke='{dot_col}' stroke-dasharray='5,4' stroke-width='1.3'/>"
        f"<circle cx='38' cy='42' r='10' fill='{dot_col}' fill-opacity='0.2'/>"
        f"<circle cx='38' cy='42' r='5.5' fill='{dot_col}' class='ci-dot {dot_cls}'/>"
        f"<text x='56' y='46' fill='{dot_col}' font-size='12' font-weight='700'>{html.escape(title)}</text>"
        f"<text x='28' y='76' fill='#d8ffe4' font-size='11'>{html.escape(line1)}</text>"
        + (f"<text x='28' y='94' fill='#d8ffe4' font-size='11'>{html.escape(line2)}</text>" if line2 else "")
        + f"<text x='28' y='124' fill='#84b895' font-size='10.5'>{html.escape(est_note)}</text>"
        "</svg>"
    )


def _render_ci_svg(row: dict[str, Any]) -> str:
    """Render the signature viewBox='0 0 520 156' Confidence Interval & Target SVG."""
    if _finite_float(row.get("ci_lo")) is None or _finite_float(row.get("ci_hi")) is None:
        if row.get("pool_criteria") or row.get("method") == "pool_check":
            return _render_pool_check_svg(row)
        return _render_diagnostic_no_ci_svg(row)

    dom = _compute_domain(row)
    if dom is None:
        return _render_diagnostic_no_ci_svg(row)

    dom_lo, dom_hi, r_lo, r_hi, lo_open, hi_open = dom
    ci_lo = float(row["ci_lo"])
    ci_hi = float(row["ci_hi"])
    est_val = _finite_float(row.get("estimate"))
    est = est_val if est_val is not None else 0.5 * (ci_lo + ci_hi)
    dot_col, box_fill, dot_cls, _ = _visual_palette(row)

    plot_x0, plot_x1 = 32.0, 488.0
    plot_w = plot_x1 - plot_x0

    def sx(val: float) -> float:
        t = (val - dom_lo) / (dom_hi - dom_lo)
        return max(plot_x0, min(plot_x1, plot_x0 + t * plot_w))

    def pill(anchor_x: float, y_top: float, text: str, border_col: str, text_col: str) -> str:
        pw = max(92.0, min(484.0, len(text) * 6.3 + 16.0))
        cx = max(14.0 + pw / 2.0, min(506.0 - pw / 2.0, anchor_x))
        rx = cx - pw / 2.0
        return (
            f"<rect x='{rx:.1f}' y='{y_top:.1f}' width='{pw:.1f}' height='19' fill='#040c06' "
            f"stroke='{border_col}' stroke-width='1'/>"
            f"<text x='{cx:.1f}' y='{y_top + 13.3:.1f}' text-anchor='middle' fill='{text_col}' "
            f"font-size='10.5' font-weight='700'>{html.escape(text)}</text>"
        )

    parts: list[str] = [
        "<svg class='ci-svg' viewBox='0 0 520 156' role='img' "
        "aria-label='95% confidence interval and predicted target diagram'>",
        f"<line x1='{plot_x0:.1f}' y1='64' x2='{plot_x1:.1f}' y2='64' stroke='#12381e' stroke-width='1'/>",
    ]

    rng = row.get("claimed_range")
    claimed = _finite_float(row.get("claimed")) if rng is None else None
    if rng is not None:
        zx0 = plot_x0 if (lo_open or r_lo is None) else sx(r_lo)
        zx1 = plot_x1 if (hi_open or r_hi is None) else sx(r_hi)
        if zx1 < zx0:
            zx0, zx1 = zx1, zx0
        zw = max(2.0, zx1 - zx0)
        z_mid = 0.5 * (zx0 + zx1)
        parts.append(
            f"<rect class='ci-target-zone' x='{zx0:.1f}' y='30' width='{zw:.1f}' height='66' "
            "fill='rgba(59,255,110,0.08)' stroke='none'/>"
        )
        if not lo_open and r_lo is not None:
            parts.append(
                f"<line class='ci-target-line' x1='{zx0:.1f}' y1='26' x2='{zx0:.1f}' y2='96' "
                "stroke='#3bff6e' stroke-width='1.5' stroke-dasharray='4,3'/>"
            )
        elif lo_open:
            parts.append(
                f"<text class='ci-open-arrow' x='{plot_x0 + 4:.1f}' y='44' fill='#3bff6e' "
                "font-size='10.5' font-weight='700'>&#9664; -inf</text>"
            )
        if not hi_open and r_hi is not None:
            parts.append(
                f"<line class='ci-target-line' x1='{zx1:.1f}' y1='26' x2='{zx1:.1f}' y2='96' "
                "stroke='#3bff6e' stroke-width='1.5' stroke-dasharray='4,3'/>"
            )
        elif hi_open:
            parts.append(
                f"<text class='ci-open-arrow' x='{plot_x1 - 4:.1f}' y='44' text-anchor='end' "
                "fill='#3bff6e' font-size='10.5' font-weight='700'>+inf &#9654;</text>"
            )
        parts.append(pill(z_mid, 5.0, f"PREDICTED ZONE: {_fmt_num(rng)}", "#2b7a44", "#9ef5b5"))
    elif claimed is not None:
        tx = sx(claimed)
        parts.append(
            f"<line class='ci-target-line' x1='{tx:.1f}' y1='25' x2='{tx:.1f}' y2='96' "
            "stroke='#9ef5b5' stroke-width='1.7' stroke-dasharray='4,3'/>"
        )
        parts.append(
            f"<polygon points='{tx:.1f},25 {tx - 4.5:.1f},31 {tx + 4.5:.1f},31' fill='#9ef5b5'/>"
        )
        parts.append(pill(tx, 5.0, f"PREDICTED: {_fmt_num(claimed)}", "#2b7a44", "#9ef5b5"))

    x_lo = sx(ci_lo)
    x_hi = sx(ci_hi)
    x_est = sx(est)
    box_x = min(x_lo, x_hi)
    box_w = max(3.0, abs(x_hi - x_lo))
    if abs(x_hi - x_lo) < 3.0:
        box_x = x_est - 1.5

    parts.extend([
        f"<rect class='ci-box' x='{box_x:.1f}' y='48' width='{box_w:.1f}' height='32' "
        f"fill='{box_fill}' stroke='{dot_col}' stroke-width='1.3'/>",
        f"<line class='ci-whisker' x1='{x_lo:.1f}' y1='64' x2='{x_hi:.1f}' y2='64' "
        f"stroke='{dot_col}' stroke-width='3'/>",
        f"<line x1='{x_lo:.1f}' y1='53' x2='{x_lo:.1f}' y2='75' stroke='{dot_col}' stroke-width='2.2'/>",
        f"<line x1='{x_hi:.1f}' y1='53' x2='{x_hi:.1f}' y2='75' stroke='{dot_col}' stroke-width='2.2'/>",
        f"<circle cx='{x_est:.1f}' cy='64' r='11.5' fill='{dot_col}' fill-opacity='0.22'/>",
        f"<circle cx='{x_est:.1f}' cy='64' r='7.5' fill='#050a06' stroke='{dot_col}' stroke-width='2'/>",
        f"<circle class='ci-dot {dot_cls}' cx='{x_est:.1f}' cy='64' r='4.8' fill='{dot_col}'/>",
        pill(x_est, 98.0, f"MEASURED: {_fmt_num(est)}  [{_fmt_num(ci_lo)}, {_fmt_num(ci_hi)}]", dot_col, dot_col),
    ])

    parts.append(
        f"<line x1='{plot_x0:.1f}' y1='126' x2='{plot_x1:.1f}' y2='126' stroke='#2c6b41' stroke-width='1.2'/>"
    )
    for k in range(5):
        frac = k / 4.0
        tx = plot_x0 + frac * plot_w
        tv = dom_lo + frac * (dom_hi - dom_lo)
        anchor = "start" if k == 0 else ("end" if k == 4 else "middle")
        parts.append(
            f"<line x1='{tx:.1f}' y1='126' x2='{tx:.1f}' y2='132' stroke='#2c6b41' stroke-width='1.2'/>"
            f"<text x='{tx:.1f}' y='146' text-anchor='{anchor}' fill='#84b895' font-size='10'>"
            f"{html.escape(_fmt_tick(tv))}</text>"
        )

    parts.append("</svg>")
    return "".join(parts)


def _render_mini_ci_svg(row: dict[str, Any]) -> str:
    """Render a compact 180x28 forest-row inline SVG for the All Claims Overview table."""
    dot_col, box_fill, dot_cls, _ = _visual_palette(row)
    if _finite_float(row.get("ci_lo")) is None or _finite_float(row.get("ci_hi")) is None:
        if row.get("pool_criteria") or row.get("method") == "pool_check":
            crit = row.get("pool_criteria") or {}
            dots: list[str] = []
            for idx, key in enumerate(("fmax", "bf", "protocol")):
                res = str(((crit.get(key) or {}) if isinstance(crit, dict) else {}).get("result", "not_computed"))
                col = "#2be86b" if res == "pass" else ("#ff4d4d" if res == "fail" else "#8aa894")
                dots.append(f"<circle cx='{28 + idx * 24}' cy='14' r='4.5' fill='{col}'/>")
            return (
                "<svg class='mini-ci-svg' viewBox='0 0 180 28' aria-hidden='true'>"
                "<rect x='4' y='4' width='172' height='20' fill='#040c06' stroke='#144926'/>"
                + "".join(dots)
                + f"<text x='98' y='18' fill='{dot_col}' font-size='9.5' font-weight='700'>POOL CHECK</text>"
                "</svg>"
            )
        return (
            "<svg class='mini-ci-svg' viewBox='0 0 180 28' aria-hidden='true'>"
            "<rect x='4' y='4' width='172' height='20' fill='#040c06' stroke='#144926' stroke-dasharray='3,3'/>"
            f"<circle cx='20' cy='14' r='4' fill='{dot_col}'/>"
            "<text x='32' y='17.5' fill='#84b895' font-size='9.5'>no 95% CI</text>"
            "</svg>"
        )

    dom = _compute_domain(row)
    if dom is None:
        return ""
    dom_lo, dom_hi, r_lo, r_hi, lo_open, hi_open = dom
    ci_lo = float(row["ci_lo"])
    ci_hi = float(row["ci_hi"])
    est_val = _finite_float(row.get("estimate"))
    est = est_val if est_val is not None else 0.5 * (ci_lo + ci_hi)
    x0, x1 = 10.0, 170.0
    w = x1 - x0

    def sx(v: float) -> float:
        return max(x0, min(x1, x0 + ((v - dom_lo) / (dom_hi - dom_lo)) * w))

    elems = [
        "<svg class='mini-ci-svg' viewBox='0 0 180 28' aria-hidden='true'>",
        "<rect x='2' y='2' width='176' height='24' fill='#040c06' stroke='#144926'/>",
        f"<line x1='{x0:.1f}' y1='14' x2='{x1:.1f}' y2='14' stroke='#12381e' stroke-width='1'/>",
    ]
    rng = row.get("claimed_range")
    claimed = _finite_float(row.get("claimed")) if rng is None else None
    if rng is not None:
        zx0 = x0 if (lo_open or r_lo is None) else sx(r_lo)
        zx1 = x1 if (hi_open or r_hi is None) else sx(r_hi)
        if zx1 < zx0:
            zx0, zx1 = zx1, zx0
        elems.append(
            f"<rect x='{zx0:.1f}' y='4' width='{max(2.0, zx1 - zx0):.1f}' height='20' fill='rgba(59,255,110,0.10)'/>"
        )
        if not lo_open and r_lo is not None:
            elems.append(
                f"<line x1='{zx0:.1f}' y1='3' x2='{zx0:.1f}' y2='25' stroke='#3bff6e' stroke-dasharray='2,2'/>"
            )
        if not hi_open and r_hi is not None:
            elems.append(
                f"<line x1='{zx1:.1f}' y1='3' x2='{zx1:.1f}' y2='25' stroke='#3bff6e' stroke-dasharray='2,2'/>"
            )
    elif claimed is not None:
        tx = sx(claimed)
        elems.append(
            f"<line x1='{tx:.1f}' y1='3' x2='{tx:.1f}' y2='25' stroke='#9ef5b5' stroke-width='1.3' stroke-dasharray='2,2'/>"
        )

    mlo, mhi, mest = sx(ci_lo), sx(ci_hi), sx(est)
    bw = max(2.5, abs(mhi - mlo))
    bx = min(mlo, mhi) if abs(mhi - mlo) >= 2.5 else mest - 1.25
    elems.extend([
        f"<rect x='{bx:.1f}' y='8' width='{bw:.1f}' height='12' fill='{box_fill}' stroke='{dot_col}' stroke-width='1'/>",
        f"<line x1='{mlo:.1f}' y1='14' x2='{mhi:.1f}' y2='14' stroke='{dot_col}' stroke-width='2'/>",
        f"<circle class='mini-dot {dot_cls}' cx='{mest:.1f}' cy='14' r='4' fill='{dot_col}'/>",
        "</svg>",
    ])
    return "".join(elems)


def _fmt_method_and_p(row: dict[str, Any]) -> str:
    method = str(row.get("method") or "-")
    if method == "pool_check":
        return "pool_check \u00b7 deterministic"
    pv = row.get("p_value")
    if pv is None:
        return method
    if row.get("p_at_floor") and row.get("p_floor") is not None:
        p_txt = f"p < {_fmt_num(row['p_floor'])}"
    else:
        p_txt = f"p = {_fmt_num(pv)}"
    if row.get("p_null") is not None:
        p_txt += f" (vs {_fmt_num(row['p_null'])})"
    return f"{method} \u00b7 {p_txt}"


def _render_ci_box(row: dict[str, Any]) -> str:
    """Render the right-hand Confidence Interval & Referee Verdict panel for one claim card."""
    _, _, _, ruling_cls = _visual_palette(row)
    target = row["claimed_range"] if row.get("claimed_range") is not None else row.get("claimed")
    est = _fmt_num(row.get("estimate"))
    if row.get("ci_lo") is not None and row.get("ci_hi") is not None:
        meas_ci = f"{est} [{_fmt_num(row.get('ci_lo'))}, {_fmt_num(row.get('ci_hi'))}]"
        interval_kind = str(row.get("interval") or "95% CI").replace("_", "-")
        kicker_right = interval_kind.upper() if "95%" in interval_kind else f"95% CI ({interval_kind})"
    elif row.get("method") == "pool_check" or row.get("pool_criteria"):
        meas_ci = f"{est} (deterministic)"
        kicker_right = "DETERMINISTIC CRITERIA"
    else:
        meas_ci = f"{est} (no CI)"
        kicker_right = "DIAGNOSTIC"

    unit = str(row.get("resampling_unit") or "-")
    n_units = row.get("n_units")
    unit_text = f"{unit} ({n_units})" if n_units is not None else unit
    method_p = _fmt_method_and_p(row)

    why = html.escape(str(row.get("why", "")))
    src = html.escape(str((row.get("evidence") or {}).get("source", "")).strip())
    r2 = _fmt_num(row.get("r_squared"))
    r2_on = str(row.get("r_squared_is_on") or "").strip()
    r2_str = f"{r2} (on {r2_on})" if r2 != "-" and r2_on else r2
    int_src = html.escape(str(row.get("interval_source") or "").strip())

    return (
        "<div class='ci-panel'>"
        "<div class='panel-kicker'>"
        "<span>CONFIDENCE INTERVAL &amp; REFEREE VERDICT</span>"
        f"<span>{html.escape(kicker_right)}</span>"
        "</div>"
        f"<div class='ci-svg-wrap'>{_render_ci_svg(row)}</div>"
        f"<div class='ci-ruling {ruling_cls}'>{html.escape(_plain_ruling(row))}</div>"
        "<div class='ci-metrics'>"
        "<div class='ci-metric'><div class='ci-metric-k'>Predicted</div>"
        f"<div class='ci-metric-v'>{html.escape(_fmt_num(target))}</div></div>"
        "<div class='ci-metric'><div class='ci-metric-k'>Measured &amp; 95% CI</div>"
        f"<div class='ci-metric-v'>{html.escape(meas_ci)}</div></div>"
        "<div class='ci-metric'><div class='ci-metric-k'>Independent Units</div>"
        f"<div class='ci-metric-v'>{html.escape(unit_text)}</div></div>"
        "<div class='ci-metric'><div class='ci-metric-k'>Method &amp; p-value</div>"
        f"<div class='ci-metric-v'>{html.escape(method_p)}</div></div>"
        "</div>"
        "<details class='ci-details'>"
        "<summary>Exact Checker Ruling &amp; Provenance</summary>"
        "<dl class='kv'>"
        f"<dt>Verdict</dt><dd>{why}</dd>"
        f"<dt>Method</dt><dd>{html.escape(str(row.get('method', '')))} ({html.escape(str(row.get('kind', '')))})</dd>"
        f"<dt>Columns</dt><dd>{html.escape(str(row.get('x', '')))} ~ {html.escape(str(row.get('y', '')))}</dd>"
        f"<dt>R squared</dt><dd>{html.escape(r2_str)}</dd>"
        + (f"<dt>Interval</dt><dd>{int_src}</dd>" if int_src else "")
        + (f"<dt>Evidence</dt><dd>{src}</dd>" if src else "")
        + "</dl></details></div>"
    )


def _format_commentary_html(raw_md: str) -> str:
    """Render `.commentary.md` without duplicating `# <id>`, `statement`, and `result_line`.

    `claimcheck.figures.commentary()` writes 5 `\\n\\n`-separated paragraphs starting with
    `# <id>`: [0] `# id`, [1] `statement`, [2] `result_line`, [3] `data_line`, [4] `marks`.
    The card header and CI box already show [0..2], so only the figure caption (`marks`)
    and `data_line` are shown beneath the plot. Custom commentary (not starting with `# `)
    is rendered cleanly verbatim.
    """
    raw = raw_md.strip()
    if not raw:
        return ""
    if not raw.startswith("# "):
        return f"<div class='commentary'>{html.escape(raw)}</div>"

    paras = [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]
    if len(paras) >= 5:
        data_txt = paras[3]
        marks_txt = "\n\n".join(paras[4:])
        return (
            f"<div class='commentary'>{html.escape(marks_txt)}"
            f"<div class='commentary-prov'>{html.escape(data_txt)}</div></div>"
        )
    if len(paras) == 4:
        return f"<div class='commentary'>{html.escape(paras[3])}</div>"
    kept = [
        p for p in paras[1:]
        if not p.startswith(("AGREES:", "REFUTED:", "UNVERIFIABLE:"))
    ]
    if kept:
        return f"<div class='commentary'>{html.escape(chr(10).join(kept))}</div>"
    return ""


def _render_how_it_works_panel() -> str:
    """Concise visual guide explaining how Claimcheck grades predictions + T002-T004 mapping."""
    return (
        "<h2>How Claimcheck Works (Referee Grading AI Claims)</h2>"
        "<section class='card'>"
        "<div class='sub'>Before looking at verdicts, you (or your LLM) pre-register a quantitative prediction "
        "in <code>context.toml</code>. Claimcheck recomputes the 95% confidence interval over declared "
        "<strong>independent resampling units</strong> and grades every claim paired with its data figure:</div>"
        "<div class='how-grid'>"
        "<div class='how-box'>"
        "<div class='how-box-title'><span class='status-dot dot-agrees'>&#9679;</span>"
        "<span class='v-agrees'>GREEN DOT = RIGHT / SUPPORTED</span></div>"
        "<svg viewBox='0 0 240 44' class='ci-svg' aria-hidden='true'>"
        "<rect x='2' y='2' width='236' height='40' fill='#030804' stroke='#144926'/>"
        "<line x1='120' y1='6' x2='120' y2='38' stroke='#9ef5b5' stroke-width='1.5' stroke-dasharray='3,2'/>"
        "<rect x='82' y='13' width='68' height='18' fill='rgba(43,232,107,0.18)' stroke='#2be86b'/>"
        "<line x1='82' y1='22' x2='150' y2='22' stroke='#2be86b' stroke-width='2.5'/>"
        "<circle cx='116' cy='22' r='5' fill='#2be86b'/>"
        "</svg>"
        "<div class='sub' style='margin:6px 0 0'>Predicted line sits inside a narrow 95% CI (or entire CI sits inside predicted zone).</div>"
        "</div>"
        "<div class='how-box'>"
        "<div class='how-box-title'><span class='status-dot dot-refuted'>&#9679;</span>"
        "<span class='v-refuted'>RED DOT = WRONG / REFUTED</span></div>"
        "<svg viewBox='0 0 240 44' class='ci-svg' aria-hidden='true'>"
        "<rect x='2' y='2' width='236' height='40' fill='#030804' stroke='#144926'/>"
        "<line x1='62' y1='6' x2='62' y2='38' stroke='#9ef5b5' stroke-width='1.5' stroke-dasharray='3,2'/>"
        "<rect x='136' y='13' width='66' height='18' fill='rgba(255,77,77,0.18)' stroke='#ff4d4d'/>"
        "<line x1='136' y1='22' x2='202' y2='22' stroke='#ff4d4d' stroke-width='2.5'/>"
        "<circle cx='169' cy='22' r='5' fill='#ff4d4d'/>"
        "</svg>"
        "<div class='sub' style='margin:6px 0 0'>Entire 95% CI misses the predicted value or zone: hypothesis is falsified by the data.</div>"
        "</div>"
        "<div class='how-box'>"
        "<div class='how-box-title'><span class='status-dot dot-unverifiable'>&#9680;</span>"
        "<span class='v-unverifiable'>AMBER DOT = UNSURE / ROLL MORE</span></div>"
        "<svg viewBox='0 0 240 44' class='ci-svg' aria-hidden='true'>"
        "<rect x='2' y='2' width='236' height='40' fill='#030804' stroke='#144926'/>"
        "<rect x='120' y='6' width='114' height='32' fill='rgba(59,255,110,0.08)'/>"
        "<line x1='120' y1='6' x2='120' y2='38' stroke='#3bff6e' stroke-width='1.5' stroke-dasharray='3,2'/>"
        "<rect x='54' y='13' width='136' height='18' fill='rgba(250,178,25,0.18)' stroke='#fab219'/>"
        "<line x1='54' y1='22' x2='190' y2='22' stroke='#fab219' stroke-width='2.5'/>"
        "<circle cx='128' cy='22' r='5' fill='#fab219'/>"
        "</svg>"
        "<div class='sub' style='margin:6px 0 0'>95% CI straddles a zone boundary or is too wide: collect more independent sessions.</div>"
        "</div>"
        "</div>"
        "<details style='margin-top:6px'><summary style='cursor:pointer;color:var(--accent);font-weight:700'>"
        "Why Dice? How This Maps Directly to Drug Discovery (T002\u2013T004)</summary>"
        "<table style='margin:8px 0 0'>"
        "<thead><tr><th>Dice Lab Concept (T001)</th><th>Drug Discovery Equivalent (T002\u2013T004)</th><th>Why the Referee Rule Matters</th></tr></thead>"
        "<tbody>"
        "<tr><td>Loaded vs fair die (<code>die_01..die_10</code>)</td>"
        "<td>Virtual screening score vs heavy-atom / random baseline on COVID Moonshot Mpro (<strong>T002</strong>)</td>"
        "<td>Paired differences (<code>roc_auc_difference</code>, <code>bedroc_difference</code>) cancel shared library variance.</td></tr>"
        "<tr><td>Independent rolling <code>session</code> (<code>resampling_unit</code>)</td>"
        "<td>Chemical scaffold / <code>series_unit</code> / MD replica (<strong>T002\u2013T003</strong>)</td>"
        "<td>Resampling individual rolls or poses treats correlated repeats as independent and fabricates narrow CIs.</td></tr>"
        "<tr><td>Felt vs glass surface (<code>mean_diff</code>, <code>pool_check</code>)</td>"
        "<td>Fluorescence vs RapidFire IC50 concordance &amp; within-series <code>pooled_sd</code> (<strong>T003</strong>)</td>"
        "<td>Hartley F-max &amp; Brown-Forsythe test whether variances across series/surfaces may be pooled at all.</td></tr>"
        "<tr><td><code>context.toml</code> + <code>results/graph.ttl</code></td>"
        "<td>Croissant, DCAT, RO-Crate &amp; Belief Propagation caveats (<strong>T004</strong>)</td>"
        "<td>Refuted upstream assumptions automatically flag downstream potency/free-energy claims in doubt.</td></tr>"
        "</tbody></table></details>"
        "</section>"
    )


def _resolve_fig_path(root: Path, raw: str | None) -> Path | None:
    if not raw:
        return None
    p = Path(raw)
    if p.is_absolute():
        return p if p.is_file() else None
    for cand in (root / p, root / "figures" / "claims" / p):
        if cand.is_file():
            return cand
    return None


def _figure_for(root: Path, row: dict[str, Any], fig_index: dict[str, dict[str, Any]]) -> tuple[Path | None, Path | None]:
    cid = str(row.get("id", ""))
    if cid in fig_index:
        entry = fig_index[cid]
        png = _resolve_fig_path(root, entry.get("figure") or entry.get("png"))
        md = _resolve_fig_path(root, entry.get("commentary"))
        if png is not None or md is not None:
            return png, md
    if cid:
        png = root / "figures" / "claims" / f"{cid}.png"
        md = root / "figures" / "claims" / f"{cid}.commentary.md"
        return (png if png.is_file() else None, md if md.is_file() else None)
    return None, None


@functools.lru_cache(maxsize=1)
def _local_gpu_status() -> str:
    """Read-only probe of the local GPU (for MD / scoring runs) via nvidia-smi, cached per process."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return f"HOST: {socket.gethostname()} ({platform.machine()}) | GPU: none detected (CPU mode)"
    try:
        r = subprocess.run(
            [exe, "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return f"HOST: {socket.gethostname()} | GPU: nvidia-smi unavailable"
    if r.returncode != 0 or not r.stdout.strip():
        return f"HOST: {socket.gethostname()} | GPU: nvidia-smi reported no device"
    gpus = [line.strip() for line in r.stdout.strip().splitlines() if line.strip()]
    summary = " ; ".join(gpus[:4]) + (f" (+{len(gpus) - 4} more)" if len(gpus) > 4 else "")
    return f"HOST: {socket.gethostname()} | GPU ({len(gpus)}): {summary}"


def _inline_png(path: Path) -> str:
    resolved = path.resolve()
    st = resolved.stat()
    key = (str(resolved), st.st_mtime_ns, st.st_size)
    with _PNG_B64_CACHE_LOCK:
        cached = _PNG_B64_CACHE.get(key)
    if cached is not None:
        return cached
    b64 = base64.b64encode(resolved.read_bytes()).decode("ascii")
    uri = f"data:image/png;base64,{b64}"
    with _PNG_B64_CACHE_LOCK:
        if len(_PNG_B64_CACHE) >= _PNG_B64_CACHE_MAX:
            _PNG_B64_CACHE.pop(next(iter(_PNG_B64_CACHE)), None)
        _PNG_B64_CACHE[key] = uri
    return uri


_TUTORIAL_LABELS: dict[str, str] = {
    "T001_loaded_dice_and_claims": "T001: 10-Dice Lab",
    "T002_moonshot_screening_and_paired_ci": "T002: Moonshot Screening",
    "T003_moonshot_replicates_and_uncertainty": "T003: Replicates & Pooling",
    "T004_moonshot_provenance_and_belief": "T004: Provenance & Belief",
    "T001_loaded_dice_and_claims/model_answer": "Sealed: T001 Model Answer",
}


def discover_tutorials(root: Path) -> list[tuple[str, str, Path, bool]]:
    """Discover sibling tutorials when `root` sits inside a `tutorials/` directory."""
    resolved = root.resolve()
    tut_dir: Path | None = None
    for cand in (resolved.parent, resolved.parent.parent):
        if cand.name == "tutorials" and cand.is_dir():
            tut_dir = cand
            break
    if tut_dir is None:
        return []
    found: list[tuple[str, str, Path, bool]] = []
    for child in sorted(tut_dir.iterdir()):
        if child.is_dir() and (child / "context.toml").is_file() and (child / "Snakefile").is_file():
            slug = child.name
            label = _TUTORIAL_LABELS.get(slug, slug)
            found.append((slug, label, child.resolve(), False))
    t1_ans = tut_dir / "T001_loaded_dice_and_claims" / "model_answer"
    if (t1_ans / "context.toml").is_file():
        slug = "T001_loaded_dice_and_claims/model_answer"
        found.append((slug, _TUTORIAL_LABELS[slug], t1_ans.resolve(), True))
    return found


def _render_tutorial_nav(root: Path, *, http_mode: bool) -> str:
    items = discover_tutorials(root)
    if len(items) <= 1:
        return ""
    resolved = root.resolve()
    links: list[str] = ["<span style='color:var(--mut);font-weight:700'>TUTORIALS:</span>"]
    for slug, label, path, is_sealed in items:
        active = path == resolved
        cls = "tut-link tut-active" if active else "tut-link"
        confirm_attr = (
            " onclick=\"return confirm('Reveal the sealed T001 model answer? Only open after finishing your investigation.');\""
            if (is_sealed and not active)
            else ""
        )
        if http_mode:
            href = f"/?exp={urllib.parse.quote(slug)}"
            links.append(f"<a class='{cls}' href='{href}'{confirm_attr}>{html.escape(label)}</a>")
        else:
            target_html = path / "results" / "dashboard.html"
            if active:
                links.append(f"<span class='{cls}'>{html.escape(label)}</span>")
            elif target_html.is_file():
                rel_href = os.path.relpath(target_html, start=resolved / "results")
                links.append(f"<a class='{cls}' href='{html.escape(rel_href)}'{confirm_attr}>{html.escape(label)}</a>")
            else:
                links.append(f"<span class='tut-link' style='opacity:.55'>{html.escape(label)} (unbuilt)</span>")
    return "<nav class='tut-nav' aria-label='Tutorials'>" + "".join(links) + "</nav>"


def _render_belief_section(belief: dict[str, Any], claim_anchors: dict[str, str]) -> str:
    nodes = belief.get("nodes") or []
    bclaims = belief.get("claims") or []
    open_qs = belief.get("open_questions") or []
    caveat_rows: list[tuple[str, str, str, str, str]] = []

    raw_caveats = belief.get("caveats")
    if isinstance(raw_caveats, list):
        for cv in raw_caveats:
            if not isinstance(cv, dict):
                continue
            art = str(cv.get("artefact", "-"))
            st = str(cv.get("status", "-"))
            triple = str(cv.get("claim") or f"{cv.get('subject', '?')} --{cv.get('predicate', '?')}--> {cv.get('object', '?')}")
            ref = str(cv.get("recomputed_from") or cv.get("tested_by") or "")
            why = str(cv.get("why") or cv.get("evidence") or "")
            caveat_rows.append((art, st, triple, ref, why))
    raw_deliv = belief.get("deliveries")
    if isinstance(raw_deliv, dict):
        for art, dinfo in raw_deliv.items():
            if not isinstance(dinfo, dict):
                continue
            for cv in dinfo.get("caveats") or []:
                if not isinstance(cv, dict):
                    continue
                st = str(cv.get("status", "-"))
                triple = str(cv.get("claim") or f"{cv.get('subject', '?')} --{cv.get('predicate', '?')}--> {cv.get('object', '?')}")
                ref = str(cv.get("recomputed_from") or cv.get("tested_by") or "")
                why = str(cv.get("why") or cv.get("evidence") or "")
                caveat_rows.append((str(art), st, triple, ref, why))

    def _ref_link(ref_key: str) -> str:
        if not ref_key:
            return "-"
        anc = claim_anchors.get(ref_key)
        return f"<a href='#{html.escape(anc)}'>{html.escape(ref_key)}</a>" if anc else html.escape(ref_key)

    cav_html = ""
    if caveat_rows:
        rows_str = "".join(
            "<tr>"
            f"<td><code>{html.escape(art)}</code></td>"
            f"<td><span class='badge {'v-refuted' if st == 'falsified' else 'v-unverifiable'}'>{html.escape(st)}</span></td>"
            f"<td><code>{html.escape(triple)}</code></td>"
            f"<td>{_ref_link(ref)}</td>"
            f"<td>{html.escape(why)}</td>"
            "</tr>"
            for art, st, triple, ref, why in caveat_rows
        )
        cav_html = (
            "<div class='sub'><strong>Deliveries &amp; Propagated Caveats</strong></div>"
            "<div class='table-wrap'><table><thead><tr>"
            "<th>Artefact</th><th>Status</th><th>Belief Triple</th><th>Linked Claim</th><th>Rationale</th>"
            f"</tr></thead><tbody>{rows_str}</tbody></table></div>"
        )

    rel_html = ""
    if bclaims:
        b_rows = []
        for bc in bclaims:
            if not isinstance(bc, dict):
                continue
            st = str(bc.get("status", "-"))
            bcls = "v-agrees" if st == "measured" else ("v-refuted" if st == "falsified" else "v-unverifiable")
            triple = f"{bc.get('subject', '?')} --{bc.get('predicate', '?')}--> {bc.get('object', '?')}"
            ref = str(bc.get("recomputed_from") or bc.get("tested_by") or "")
            ev = str(bc.get("evidence") or bc.get("note") or "-")
            b_rows.append(
                "<tr>"
                f"<td><code>{html.escape(triple)}</code></td>"
                f"<td><span class='badge {bcls}'>{html.escape(st)}</span></td>"
                f"<td>{_ref_link(ref)}</td>"
                f"<td>{html.escape(ev)}</td>"
                "</tr>"
            )
        rel_html = (
            "<div class='sub'><strong>Belief Graph Relations</strong></div>"
            "<div class='table-wrap'><table><thead><tr>"
            "<th>Triple</th><th>Status</th><th>Tested By</th><th>Evidence</th>"
            f"</tr></thead><tbody>{''.join(b_rows)}</tbody></table></div>"
        )

    full_json = html.escape(json.dumps(belief, indent=2))
    return (
        "<h2 id='sec-belief'>Belief Propagation (results/belief.json)</h2>"
        "<section class='card'>"
        "<div class='meta'>"
        f"<span>NODES: {len(nodes)}</span>"
        f"<span>BELIEF CLAIMS: {len(bclaims)}</span>"
        f"<span>CAVEATS: {len(caveat_rows)}</span>"
        f"<span>OPEN ASSUMPTIONS: {len(open_qs)}</span>"
        "</div>"
        + cav_html
        + rel_html
        + "<details style='margin-top:8px'><summary style='cursor:pointer;color:var(--mut)'>"
        "Inspect full results/belief.json</summary>"
        "<pre style='margin:8px 0 0;white-space:pre-wrap;max-height:420px;overflow:auto;"
        f"font-size:12px;background:#030704;border:1px solid var(--line);padding:8px'>{full_json}</pre>"
        "</details></section>"
    )


def _render_graph_section(root: Path) -> str:
    graph_path = root / "results" / "graph.ttl"
    croissant_path = root / "results" / "croissant.json"
    dcat_path = root / "results" / "dcat.ttl"
    if not (graph_path.is_file() or croissant_path.is_file() or dcat_path.is_file()):
        return ""
    ttl_text = graph_path.read_text(encoding="utf-8") if graph_path.is_file() else ""
    ttl_lines = [ln for ln in ttl_text.splitlines() if ln.strip()]
    prefixes = [ln for ln in ttl_lines if ln.startswith("@prefix")]
    type_counts: dict[str, int] = {}
    for m in re.finditer(r"\ba\s+([A-Za-z0-9_]+:[A-Za-z0-9_]+)", ttl_text):
        kind = m.group(1).split(":", 1)[-1]
        type_counts[kind] = type_counts.get(kind, 0) + 1

    croissant_meta = ""
    if croissant_path.is_file():
        try:
            cdoc = json.loads(croissant_path.read_text(encoding="utf-8"))
            rsets = cdoc.get("recordSet") or []
            n_fields = sum(len(rs.get("field") or []) for rs in rsets if isinstance(rs, dict))
            croissant_meta = f"<span>CROISSANT: {len(rsets)} recordSet(s), {n_fields} field(s)</span>"
        except (OSError, json.JSONDecodeError):
            croissant_meta = "<span>CROISSANT: present</span>"

    dcat_meta = ""
    if dcat_path.is_file():
        n_dcat = len([ln for ln in dcat_path.read_text(encoding="utf-8").splitlines() if ln.strip()])
        dcat_meta = f"<span>DCAT: {n_dcat} lines</span>"

    kind_spans = "".join(f"<span>RDF {html.escape(k)}: {v}</span>" for k, v in sorted(type_counts.items()))
    return (
        "<h2 id='sec-graph'>Ontology &amp; Provenance Graph (results/graph.ttl)</h2>"
        "<section class='card'>"
        "<div class='meta'>"
        + (f"<span>GRAPH.TTL: {len(ttl_lines)} lines ({len(prefixes)} prefixes)</span>" if ttl_text else "")
        + croissant_meta
        + dcat_meta
        + kind_spans
        + "</div>"
        + (
            "<details><summary style='cursor:pointer;color:var(--mut)'>"
            "Inspect RDF Turtle triples (results/graph.ttl)</summary>"
            "<pre style='margin:8px 0 0;white-space:pre-wrap;max-height:420px;overflow:auto;"
            f"font-size:12px;background:#030704;border:1px solid var(--line);padding:8px'>{html.escape(ttl_text)}</pre>"
            "</details>"
            if ttl_text
            else "<div class='nofig'>results/graph.ttl has not been built yet. Run Snakemake target <code>all</code>.</div>"
        )
        + "</section>"
    )


def _figure_img_html(
    root: Path,
    png_path: Path,
    cid: str,
    *,
    inline_figures: bool,
    active_exp: str = "",
) -> str:
    alt = html.escape(cid)
    if not inline_figures:
        claims_fig_dir = (root / "figures" / "claims").resolve()
        resolved_png = png_path.resolve()
        if resolved_png.parent == claims_fig_dir and resolved_png.suffix.lower() == ".png":
            st = resolved_png.stat()
            exp_q = f"&exp={urllib.parse.quote(active_exp)}" if active_exp else ""
            src = f"/figures/claims/{urllib.parse.quote(resolved_png.name)}?v={st.st_mtime_ns}{exp_q}"
            return f"<div class='figbox'><img src='{src}' alt='{alt}' decoding='async'></div>"
    return f"<div class='figbox'><img src='{_inline_png(png_path)}' alt='{alt}'></div>"


def render(
    root: Path | str,
    *,
    inline_figures: bool = True,
    active_exp: str = "",
) -> str:
    """Build the HTML dashboard string for one claimcheck directory.

    `inline_figures=True` (default) embeds PNGs as `data:image/png;base64,...` so
    `build()` writes a single portable HTML file. `inline_figures=False` (used by
    `create_server` in `--serve` mode) emits lightweight `/figures/claims/<name>?v=...`
    URLs for fast live refreshes.
    """
    root = Path(root).resolve()
    claims_path = root / "results" / "claims.json"
    if not claims_path.is_file():
        raise FileNotFoundError(f"no verdicts file at {claims_path}; run `claimcheck.relate` first")
    claims = json.loads(claims_path.read_text(encoding="utf-8"))

    fig_index: dict[str, dict[str, Any]] = {}
    idx_path = root / "figures" / "claims" / "index.json"
    if idx_path.is_file():
        raw_idx = json.loads(idx_path.read_text(encoding="utf-8"))
        entries = raw_idx if isinstance(raw_idx, list) else raw_idx.get("figures", [])
        for entry in entries:
            if isinstance(entry, dict) and entry.get("id"):
                fig_index[str(entry["id"])] = entry

    belief_path = root / "results" / "belief.json"
    belief = json.loads(belief_path.read_text(encoding="utf-8")) if belief_path.is_file() else None

    proposals_path = root / "results" / "proposals.json"
    proposals_doc = json.loads(proposals_path.read_text(encoding="utf-8")) if proposals_path.is_file() else None
    if proposals_doc is None:
        from claimcheck import propose as _propose
        proposals_list = _propose.extract_questions(root)
    else:
        proposals_list = proposals_doc.get("questions") or []

    open_only = [q for q in proposals_list if not q.get("answer")]
    n_answered = len(proposals_list) - len(open_only)

    project = html.escape(str(claims.get("project", root.name)))
    verdicts = claims.get("verdicts") or {}
    rels = claims.get("relationships") or []
    n_spec = int(claims.get("n_spec_errors") or 0)

    table_rows: list[str] = []
    cards: list[str] = []
    claim_anchors: dict[str, str] = {}
    for i, r in enumerate(rels):
        cid = str(r.get("id") or f"claim_{i + 1}")
        anchor = f"claim-{re.sub(r'[^A-Za-z0-9_-]+', '-', cid)}"
        claim_anchors[cid] = anchor
        claim_anchors.setdefault(f"{r.get('x', '')} ~ {r.get('y', '')}", anchor)
        bcls = _badge_class(r)
        blabel = _badge_label(r)
        dot_html = _status_dot_html(r)
        stmt = _claim_statement(r)
        target = r["claimed_range"] if r.get("claimed_range") is not None else r.get("claimed")
        est = _fmt_num(r.get("estimate"))
        ci = f"[{_fmt_num(r.get('ci_lo'))}, {_fmt_num(r.get('ci_hi'))}]" if r.get("ci_lo") is not None else "-"
        unit = str(r.get("resampling_unit") or "-")
        n_units = r.get("n_units")
        unit_text = f"{unit} ({n_units})" if n_units is not None else unit
        pv = _fmt_num(r.get("p_value"))
        if r.get("p_value") is not None and r.get("p_null") is not None:
            pv = f"{pv} (vs {_fmt_num(r['p_null'])})"
        r2 = _fmt_num(r.get("r_squared"))

        table_rows.append(
            "<tr>"
            f"<td>{dot_html} <a href='#{html.escape(anchor)}'>{html.escape(cid)}</a></td>"
            f"<td>{html.escape(str(r.get('method', '')))}</td>"
            f"<td>{_render_mini_ci_svg(r)}</td>"
            f"<td>{html.escape(_fmt_num(target))}</td>"
            f"<td>{html.escape(est)} {html.escape(ci if ci != '-' else '')}</td>"
            f"<td>{html.escape(unit_text)}</td>"
            f"<td>{html.escape(pv)}</td>"
            f"<td>{html.escape(r2)}</td>"
            f"<td><span class='badge {bcls}'>{html.escape(blabel)}</span></td>"
            "</tr>"
        )

        png_path, md_path = _figure_for(root, r, fig_index)
        if png_path is not None:
            fig_html = _figure_img_html(root, png_path, cid, inline_figures=inline_figures, active_exp=active_exp)
        else:
            fig_html = "<div class='nofig'>[no figure rendered at figures/claims/" + html.escape(cid) + ".png]</div>"

        commentary_html = ""
        if md_path is not None:
            commentary_html = _format_commentary_html(md_path.read_text(encoding="utf-8"))

        fig_panel_html = (
            "<div class='fig-panel'>"
            "<div class='panel-kicker'>"
            "<span>DATA FIGURE</span>"
            f"<span>figures/claims/{html.escape(cid)}.png</span>"
            "</div>"
            f"{fig_html}"
            f"{commentary_html}"
            "</div>"
        )

        cards.append(
            f"<section class='card' id='{html.escape(anchor)}'>"
            "<div class='card-head'>"
            "<div class='card-title-wrap'>"
            f"{dot_html}"
            f"<span class='cid'>{html.escape(cid)}</span>"
            f"<span class='claim-stmt'>{html.escape(stmt)}</span>"
            "</div>"
            f"<span class='badge {bcls}'>{html.escape(blabel)}</span>"
            "</div>"
            "<div class='card-grid'>"
            f"{fig_panel_html}"
            f"{_render_ci_box(r)}"
            "</div></section>"
        )

    proposals_section = ""
    if proposals_list:
        q_cards: list[str] = []
        for q in proposals_list:
            ans = q.get("answer")
            if ans:
                ans_html = (
                    "<div style='border-left:2px solid var(--ok);padding-left:10px'>"
                    "<div><strong>Proposed experiment</strong> "
                    f"<span class='sub'>({html.escape(str(ans.get('answered_by', 'operator')))}, "
                    f"{html.escape(str(ans.get('answered_at', '')))})</span></div>"
                    f"<div>{html.escape(str(ans.get('proposed_experiment', '')))}</div>"
                    + (
                        f"<div class='sub'>Expected cost: {html.escape(str(ans['expected_cost']))}</div>"
                        if ans.get("expected_cost")
                        else ""
                    )
                    + (
                        f"<pre style='margin:6px 0 0;white-space:pre-wrap;font-size:12px;color:var(--fg)'>"
                        f"{html.escape(str(ans['next_claim_toml']))}</pre>"
                        if ans.get("next_claim_toml")
                        else ""
                    )
                    + "</div>"
                )
                status_badge = "<span class='badge v-agrees'>answered</span>"
            else:
                sugg = str(q.get("suggested_experiment") or "")
                ans_html = (
                    (
                        "<div style='border-left:2px solid var(--warn);padding-left:10px;margin-bottom:8px'>"
                        "<div><strong>Claimcheck suggestion</strong></div>"
                        f"<div>{html.escape(sugg)}</div></div>"
                        if sugg
                        else ""
                    )
                    + "<div class='nofig'>Unanswered by operator/LLM. Run <code>python -m claimcheck.propose . --llm</code> "
                    "or connect an MCP agent via <code>python -m claimcheck.mcp_server .</code> to write an answer beside this question.</div>"
                )
                status_badge = "<span class='badge v-unverifiable'>open</span>"
            q_cards.append(
                "<section class='card'>"
                "<div class='card-head'>"
                f"<span class='cid'>{html.escape(str(q.get('id', '')))} "
                f"<span class='sub'>[{html.escape(str(q.get('kind', '')))}]</span></span>"
                f"{status_badge}</div>"
                "<div class='card-grid'>"
                f"<div><strong>Question</strong><div>{html.escape(str(q.get('question', '')))}</div></div>"
                f"<div>{ans_html}</div>"
                "</div></section>"
            )
        proposals_section = "<h2>Open Questions and Proposed Experiments</h2>" + "".join(q_cards)

    belief_section = _render_belief_section(belief, claim_anchors) if belief is not None else ""
    graph_section = _render_graph_section(root)

    llm_context = json.dumps({
        "project": claims.get("project", root.name),
        "active_exp": active_exp,
        "verdicts": verdicts,
        "relationships": [
            {
                "id": r.get("id"),
                "method": r.get("method"),
                "claimed": r.get("claimed"),
                "claimed_range": r.get("claimed_range"),
                "estimate": r.get("estimate"),
                "ci_lo": r.get("ci_lo"),
                "ci_hi": r.get("ci_hi"),
                "verdict": r.get("verdict"),
                "why": r.get("why"),
            }
            for r in rels
        ],
        "open_questions": [
            {"id": q.get("id"), "kind": q.get("kind"), "question": q.get("question")}
            for q in open_only
        ],
    }).replace("</", "<\\/")

    has_claude = shutil.which("claude") is not None
    default_provider = "claude-cli" if has_claude else "ollama"
    default_url = "" if has_claude else "http://localhost:11434/v1/chat/completions"
    default_model = "" if has_claude else "llama3.2"
    py_exe = sys.executable or "python"

    def _opt(val: str, label: str) -> str:
        sel = " selected" if val == default_provider else ""
        return f"<option value='{val}'{sel}>{html.escape(label)}</option>"

    llm_panel = (
        "<h2 id='sec-llm'>Connect Your LLM / Experiment Advisor</h2>"
        "<section class='card'>"
        "<div class='sub'>Requests from <code>[ASK LLM]</code> route through the local dashboard server "
        "(<code>POST /api/ask</code>, no browser CORS errors). Choose <strong>Claude Code CLI</strong> to use "
        "your local <code>claude</code> login with no API key, or pick Anthropic / OpenAI / Gemini / Ollama.</div>"
        "<div class='llm-grid'>"
        "<div><label for='cc-provider'>Provider</label>"
        "<select id='cc-provider'>"
        + _opt("claude-cli", "Claude Code CLI (no API key)")
        + _opt("anthropic", "Anthropic API (Claude)")
        + _opt("ollama", "Local Ollama (localhost:11434)")
        + _opt("openai", "OpenAI / Compatible API")
        + _opt("gemini", "Google Gemini API")
        + "</select></div>"
        "<div><label for='cc-model'>Model (optional for Claude CLI)</label>"
        f"<input id='cc-model' type='text' value='{html.escape(default_model)}' placeholder='default'></div>"
        "<div><label for='cc-url'>Endpoint URL (optional)</label>"
        f"<input id='cc-url' type='text' value='{html.escape(default_url)}' placeholder='auto'></div>"
        "<div><label for='cc-key'>API Key (blank for CLI / env var)</label>"
        "<input id='cc-key' type='password' placeholder='optional (uses env var if blank)'></div>"
        "</div>"
        "<div style='margin:8px 0'><label for='cc-prompt'>Ask your LLM to design or explain the next experiment</label>"
        "<textarea id='cc-prompt' rows='3'>Given the current claimcheck dashboard state, propose the next experiment and the [[relationships]] block to register in context.toml.</textarea></div>"
        "<div style='display:flex;gap:10px;align-items:center;flex-wrap:wrap'>"
        "<button id='cc-ask' type='button'>[ASK LLM]</button>"
        "<span id='cc-status' class='sub'>Ready.</span>"
        "</div>"
        "<pre id='cc-reply' style='margin:10px 0 0;white-space:pre-wrap;font-size:12.5px;border-top:1px solid var(--line);padding-top:8px'></pre>"
        "<details style='margin-top:10px'><summary style='cursor:pointer;color:var(--mut)'>How to connect MCP / Claude CLI / Ollama / Gemini / OpenAI / Anthropic</summary>"
        "<pre style='margin:8px 0 0;white-space:pre-wrap;font-size:12px;color:var(--mut)'>"
        "# 1. Live dashboard server (enables [ASK LLM] above without CORS):\n"
        f"{html.escape(py_exe)} -m claimcheck.dashboard {html.escape(str(root))} --serve --open\n\n"
        "# 2. Gemini / OpenAI / Anthropic / Ollama via CLI:\n"
        "ANTHROPIC_API_KEY=... python -m claimcheck.propose . --llm\n"
        "GEMINI_API_KEY=... python -m claimcheck.propose . --llm\n"
        "OPENAI_API_KEY=... python -m claimcheck.propose . --llm\n"
        "CLAIMCHECK_LLM_URL=http://localhost:11434/v1 CLAIMCHECK_LLM_MODEL=llama3.2 python -m claimcheck.propose . --llm\n\n"
        "# 3. MCP server (Antigravity, Claude Desktop, Claude Code, Cursor):\n"
        "{\"mcpServers\":{\"claimcheck\":{\"command\":\""
        + html.escape(py_exe)
        + "\",\"args\":[\"-m\",\"claimcheck.mcp_server\",\""
        + html.escape(str(root))
        + "\"]}}}"
        "</pre></details>"
        "</section>"
        f"<script>const CC_STATE={llm_context};"
        "function ccCopy(text,label){"
        "const fb=document.getElementById('step-feedback');"
        "if(navigator.clipboard&&navigator.clipboard.writeText){"
        "navigator.clipboard.writeText(text).then(()=>{fb.textContent='Copied '+label+' to clipboard.';})"
        ".catch(()=>{fb.textContent='Select and copy '+label+' below.';});"
        "}else{const ta=document.createElement('textarea');ta.value=text;document.body.appendChild(ta);"
        "ta.select();try{document.execCommand('copy');fb.textContent='Copied '+label+' to clipboard.';}"
        "catch(_){fb.textContent='Select and copy '+label+' below.';}document.body.removeChild(ta);}}"
        "document.getElementById('btn-step-1').addEventListener('click',()=>{"
        "ccCopy(document.getElementById('mcp-json-block').textContent,'MCP JSON config');"
        "document.getElementById('panel-step-1').scrollIntoView({behavior:'smooth'});});"
        "document.getElementById('btn-copy-claude').addEventListener('click',()=>{"
        "ccCopy(document.getElementById('claude-cmd-block').textContent,'Claude MCP command');});"
        "document.getElementById('btn-auto-mcp').addEventListener('click',async()=>{"
        "const fb=document.getElementById('step-feedback');"
        "if(!location.protocol.startsWith('http')){fb.textContent='Run `python start_tutorial.py` (or `--serve`) for one-click auto-connect.';return;}"
        "fb.textContent='Self-testing and registering claimcheck MCP server in Claude Code...';"
        "try{const res=await fetch('/api/connect-mcp',{method:'POST'});const d=await res.json();"
        "fb.textContent=d.ok?('CONNECTED: '+d.claude+' (restart or reconnect Claude).'):('MCP setup failed: '+(d.error||'unknown error'));"
        "}catch(e){fb.textContent='MCP setup failed: '+String(e);}});"
        "document.getElementById('btn-copy-mcp').addEventListener('click',()=>{"
        "ccCopy(document.getElementById('mcp-json-block').textContent,'MCP JSON config');});"
        "document.getElementById('btn-copy-agy').addEventListener('click',()=>{"
        "ccCopy(document.getElementById('agy-cmd-block').textContent,'agy mcp add command');});"
        "document.getElementById('btn-step-2').addEventListener('click',()=>{"
        "const el=document.getElementById('panel-step-2')||document.getElementById('sec-mcp');"
        "el.scrollIntoView({behavior:'smooth'});"
        "document.getElementById('step-feedback').textContent='Showing allowed experiment procedures.';});"
        "document.getElementById('btn-step-3').addEventListener('click',()=>{"
        "document.getElementById('sec-llm').scrollIntoView({behavior:'smooth'});"
        "const pr=document.getElementById('cc-prompt');pr.focus();"
        "document.getElementById('step-feedback').textContent='Jumped to LLM / Experiment Advisor.';});"
        "document.getElementById('btn-step-4').addEventListener('click',()=>{"
        "const el=document.getElementById('sec-claims')||document.getElementById('sec-empty')||document.getElementById('sec-mcp');"
        "el.scrollIntoView({behavior:'smooth'});"
        "document.getElementById('step-feedback').textContent='Showing adjudicated claims and figures.';});"
        "document.getElementById('btn-refresh').addEventListener('click',()=>{location.reload();});"
        "const CC_DEFAULTS={'claude-cli':{m:'',u:''},'anthropic':{m:'claude-sonnet-4-20250514',u:''},"
        "'ollama':{m:'llama3.2',u:'http://localhost:11434/v1/chat/completions'},"
        "'openai':{m:'gpt-4o-mini',u:'https://api.openai.com/v1/chat/completions'},'gemini':{m:'gemini-2.5-flash',u:''}};"
        "document.getElementById('cc-provider').addEventListener('change',(ev)=>{"
        "const d=CC_DEFAULTS[ev.target.value]||{m:'',u:''};"
        "document.getElementById('cc-model').value=d.m;document.getElementById('cc-url').value=d.u;});"
        "document.getElementById('cc-ask').addEventListener('click',async()=>{"
        "const st=document.getElementById('cc-status'),out=document.getElementById('cc-reply');"
        "const provider=document.getElementById('cc-provider').value;"
        "const url=document.getElementById('cc-url').value.trim();"
        "const model=document.getElementById('cc-model').value.trim();"
        "const key=document.getElementById('cc-key').value.trim();"
        "const q=document.getElementById('cc-prompt').value.trim();"
        "if(!location.protocol.startsWith('http')){"
        "st.textContent='Static file:// mode.';"
        "out.textContent='Start the local dashboard server so /api/ask can call your LLM without CORS errors:\\n  python start_tutorial.py\\nor:\\n  python -m claimcheck.dashboard . --serve --open';return;}"
        "st.textContent='Sending request via local server ('+provider+')...';out.textContent='';"
        "try{const res=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},"
        "body:JSON.stringify({provider,model,url,api_key:key,prompt:q})});"
        "const data=await res.json();"
        "if(!res.ok||!data.ok){st.textContent='Error ('+provider+').';out.textContent=data.error||JSON.stringify(data,null,2);return;}"
        "st.textContent='Done ('+(data.by||provider)+').';out.textContent=data.reply||'';"
        "}catch(e){st.textContent='Request failed.';out.textContent=String(e);}});"
        "</script>"
    )

    has_dice_lab = (root / "dice_lab.py").is_file()
    repo_root = str(Path(__file__).resolve().parents[1])
    mcp_cfg = json.dumps({
        "mcpServers": {
            "claimcheck": {
                "command": py_exe,
                "args": ["-m", "claimcheck.mcp_server", str(root)],
                "env": {"PYTHONPATH": repo_root},
            }
        }
    }, indent=2)
    claude_cmd = (
        f"claude mcp add -s local claimcheck --env PYTHONPATH={repo_root} "
        f"-- {py_exe} -m claimcheck.mcp_server {root}"
    )
    agy_cmd = f"agy mcp add claimcheck -- env PYTHONPATH={repo_root} {py_exe} -m claimcheck.mcp_server {root}"
    mcp_banner = (
        "<h2 id='sec-mcp'>MCP Operator Loop (Click Any Step)</h2>"
        "<section class='card'>"
        "<div style='display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:10px'>"
        "<button type='button' id='btn-step-1'>1. CONNECT YOUR LLM VIA MCP</button>"
        "<span>-&gt;</span>"
        "<button type='button' id='btn-step-2'>2. ALLOWED PROCEDURES"
        + (" (roll_dice, get_dice_statistics)" if has_dice_lab else "")
        + "</button>"
        "<span>-&gt;</span>"
        "<button type='button' id='btn-step-3'>3. REGISTER CLAIMS &amp; RUN SNAKEMAKE</button>"
        "<span>-&gt;</span>"
        "<button type='button' id='btn-step-4'>4. VIEW CLAIMS, FIGURES &amp; GRAPH</button>"
        "<button type='button' id='btn-refresh' style='margin-left:auto'>[REFRESH DASHBOARD]</button>"
        "</div>"
        "<div id='step-feedback' class='sub' style='margin-bottom:8px'>Click a step above to copy the MCP config, inspect allowed procedures, or jump to the LLM advisor.</div>"
        "<div id='panel-step-1'>"
        "<div class='sub'><strong>Claude Code (project-local MCP registration — run in your terminal):</strong></div>"
        f"<pre id='claude-cmd-block' style='margin:4px 0 8px;white-space:pre-wrap;font-size:12px;background:#030704;border:1px solid var(--line);padding:6px 8px'>{html.escape(claude_cmd)}</pre>"
        "<div class='sub'><strong>Antigravity CLI (or paste JSON below into Claude Desktop / Cursor):</strong></div>"
        f"<pre id='agy-cmd-block' style='margin:4px 0 8px;white-space:pre-wrap;font-size:12px;background:#030704;border:1px solid var(--line);padding:6px 8px'>{html.escape(agy_cmd)}</pre>"
        f"<pre id='mcp-json-block' style='margin:6px 0;white-space:pre-wrap;font-size:12px;background:#030704;border:1px solid var(--line);padding:8px'>{html.escape(mcp_cfg)}</pre>"
        "<div style='display:flex;gap:8px;flex-wrap:wrap;margin-bottom:8px'>"
        "<button type='button' id='btn-auto-mcp'>[AUTO-CONNECT CLAUDE MCP]</button>"
        "<button type='button' id='btn-copy-claude'>[COPY CLAUDE MCP CMD]</button>"
        "<button type='button' id='btn-copy-agy'>[COPY AGY MCP CMD]</button>"
        "<button type='button' id='btn-copy-mcp'>[COPY MCP JSON]</button>"
        "</div>"
        "</div>"
        + (
            "<div id='panel-step-2' style='border-top:1px solid var(--line);padding-top:8px;margin-top:8px'>"
            "<div class='sub'><strong>Allowed experiment procedures &amp; self-healing MCP tools in this lab:</strong></div>"
            "<pre style='margin:6px 0 0;white-space:pre-wrap;font-size:12px;background:#030704;border:1px solid var(--line);padding:8px'>"
            "1) claimcheck_roll_dice(die_ids=['die_01','die_02','die_03'], n_sessions=10, rolls_per_session=10, surface='felt', out_csv='data/b1.csv', per_die_dir='data/per_die')\n"
            "   -> max 3 dice per call (die_01..die_10); surfaces: 'felt', 'glass', or 'both' (writes is_glass &amp; is_first_die columns for mean_diff / pool_check).\n"
            "2) claimcheck_get_dice_statistics(csv_path='data/b1.csv')  -> descriptive counts &amp; means only (not verdicts).\n"
            "3) claimcheck_get_schema() / claimcheck_get_context() / claimcheck_register_claim(toml_block='...') / claimcheck_remove_claim(...)\n"
            "   -> inspect exact TOML templates, upsert or delete claims/datasets cleanly, and validate with claimcheck_validate().\n"
            "4) claimcheck_run_snakemake(target='all') &amp; claimcheck_get_verdicts()  -> adjudicates claims, draws figures + CI diagrams, updates graph.ttl."
            "</pre></div>"
            if has_dice_lab
            else ""
        )
        + "</section>"
    )

    in_dice_tutorial = has_dice_lab or (root.parent / "dice_lab.py").is_file()
    how_panel = _render_how_it_works_panel() if (in_dice_tutorial or not rels) else ""

    empty_banner = (
        "<section class='card' id='sec-empty'><div class='nofig'>[WAITING FOR YOUR LLM VIA MCP] "
        "No experiments have been run yet. Connect your LLM to the MCP server above so it can call "
        + ("<code>claimcheck_roll_dice</code> and <code>claimcheck_get_dice_statistics</code>, " if has_dice_lab else "")
        + "register claims with <code>claimcheck_register_claim</code>, and run <code>claimcheck_run_snakemake</code>. "
        "Click <strong>[REFRESH DASHBOARD]</strong> after each run to view new claims (figure + confidence interval box) and open questions.</div></section>"
        if not rels
        else ""
    )

    brief_panel = (
        "<h2>Investigation Brief (Question, Hypothesis, and Deliverable)</h2>"
        "<section class='card'>"
        "<dl class='kv'>"
        "<dt>Question</dt><dd>Among 10 six-sided dice (<code>die_01</code> to <code>die_10</code>) across two surfaces "
        "(<code>felt</code>, <code>glass</code>), which die or dice are unfair, under what condition, and by how much?</dd>"
        "<dt>Null hypothesis</dt><dd>Every die is fair on both surfaces (mean = 3.500, P(6) = 1/6, zero difference between surfaces or pairs of dice).</dd>"
        "<dt>Experiments</dt><dd>Only two procedures are allowed: <code>claimcheck_roll_dice</code> (at most 3 dice per call) "
        "and <code>claimcheck_get_dice_statistics</code> (descriptive summary). Register every claim in <code>context.toml</code> "
        "and run Snakemake via MCP so verdicts, figures, and <code>results/graph.ttl</code> appear here.</dd>"
        "<dt>Expected answer</dt><dd>Name which die or dice are unfair, state the bias magnitude with 95% CI and resampling unit, "
        "state any surface dependence, and include a known-answer claim and a fair-die control. Do not read "
        "<code>SEALED_ANSWER_KEY.md</code> or <code>model_answer/</code> until done.</dd>"
        "</dl></section>"
        if has_dice_lab
        else ""
    )

    tut_nav = _render_tutorial_nav(root, http_mode=not inline_figures)

    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>claimcheck :: {project}</title>"
        f"<style>{_CSS}</style></head><body><div class='wrap'>"
        + tut_nav
        + f"<h1>claimcheck :: {project}</h1>"
        f"<div class='sub'>Directory: {html.escape(str(root))}</div>"
        f"<div class='sub'>{html.escape(_local_gpu_status())}</div>"
        "<div class='meta'>"
        f"<span>CLAIMS: {len(rels)}</span>"
        f"<span class='v-agrees'>AGREES: {verdicts.get('agrees', 0)}</span>"
        f"<span class='v-refuted'>REFUTED: {verdicts.get('refuted', 0)}</span>"
        f"<span class='v-unverifiable'>UNVERIFIABLE: {verdicts.get('unverifiable', 0)}</span>"
        f"<span>SPEC ERRORS: {n_spec}</span>"
        f"<span>OPEN QUESTIONS: {len(open_only)}</span>"
        + (f"<span class='v-agrees'>ANSWERED: {n_answered}</span>" if n_answered > 0 else "")
        + f"<span>RELATE: {html.escape(str(claims.get('relate_sha256', '-')))}</span>"
        f"<span>CONTEXT: {html.escape(str(claims.get('context_sha256', '-')))}</span>"
        "</div>"
        + how_panel
        + brief_panel
        + mcp_banner
        + empty_banner
        + (
            "<h2 id='sec-claims'>All Claims Overview (Confidence Intervals at a Glance)</h2>"
            "<div class='table-wrap'><table><thead><tr>"
            "<th>Claim</th><th>Method</th><th>95% CI vs Prediction</th><th>Predicted</th><th>Measured &amp; 95% CI</th>"
            "<th>Unit (N)</th><th>p</th><th>R2</th><th>Verdict</th>"
            "</tr></thead><tbody>"
            + "".join(table_rows)
            + "</tbody></table></div>"
            "<h2>Claims: Data Figure &amp; Confidence Interval Verdict</h2>"
            + "".join(cards)
            if rels
            else ""
        )
        + proposals_section
        + belief_section
        + graph_section
        + llm_panel
        + "</div></body></html>\n"
    )


def build(root: Path | str, output: Path | str | None = None) -> Path:
    """Atomically write the self-contained HTML dashboard and return its path."""
    root = Path(root).resolve()
    out = Path(output) if output is not None else root / "results" / "dashboard.html"
    return atomic_write_text(out, render(root, inline_figures=True), encoding="utf-8")


def launch_browser(target: str) -> bool:
    """Open `target` in the default browser, detached from this process's stdin, stdout and stderr.

    `webbrowser.open` on Linux runs xdg-open with this process's file descriptors, and the browser it starts
    keeps them. Anything reading this process's output (Snakemake under `subprocess.run(capture_output=True)`,
    pytest, an MCP client) then waits for an EOF that never comes; on 2026-12-04 that hung the full test suite
    for 7 h with Slack, the desktop's handler for .html, holding the pipes.
    """
    if sys.platform.startswith("linux"):
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            return False
        opener = shutil.which("xdg-open")
        if opener is None:
            return False
        subprocess.Popen(
            [opener, target],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        return True
    return bool(webbrowser.open(target))


def open_dashboard(path: Path | str) -> bool:
    """Open the built dashboard in the default browser when a display is available."""
    return launch_browser(Path(path).resolve().as_uri())


def _dashboard_state(exp_root: Path) -> dict[str, Any]:
    claims_path = exp_root / "results" / "claims.json"
    claims = json.loads(claims_path.read_text(encoding="utf-8")) if claims_path.is_file() else {}
    rels = claims.get("relationships") or []
    proposals_path = exp_root / "results" / "proposals.json"
    proposals_doc = json.loads(proposals_path.read_text(encoding="utf-8")) if proposals_path.is_file() else None
    if proposals_doc is not None:
        questions = proposals_doc.get("questions") or []
    elif claims_path.is_file():
        from claimcheck import propose as _propose
        questions = _propose.extract_questions(exp_root)
    else:
        questions = []
    open_only = [q for q in questions if not q.get("answer")]
    return {
        "project": claims.get("project", exp_root.name),
        "verdicts": claims.get("verdicts") or {},
        "relationships": [
            {
                "id": r.get("id"),
                "method": r.get("method"),
                "claimed": r.get("claimed"),
                "claimed_range": r.get("claimed_range"),
                "estimate": r.get("estimate"),
                "ci_lo": r.get("ci_lo"),
                "ci_hi": r.get("ci_hi"),
                "verdict": r.get("verdict"),
                "why": r.get("why"),
            }
            for r in rels
        ],
        "open_questions": [
            {"id": q.get("id"), "kind": q.get("kind"), "question": q.get("question")}
            for q in open_only
        ],
        "has_dice_lab": (exp_root / "dice_lab.py").is_file(),
    }


def _ask_llm(
    exp_root: Path,
    *,
    provider: str,
    prompt: str,
    model: str = "",
    url: str = "",
    api_key: str = "",
) -> tuple[str, str]:
    """Answer a dashboard advisor prompt server-side (avoids browser CORS and supports local Claude CLI)."""
    from claimcheck import propose as _propose

    prov = (provider or "claude-cli").strip().lower()
    state = _dashboard_state(exp_root)
    full_prompt = (
        "You are a claimcheck scientific advisor. Be concise, plain scientific register, no em dashes. "
        "Suggest concrete next experiments and valid [[relationships]] TOML blocks.\n\n"
        f"User question:\n{prompt.strip()}\n\n"
        f"Current claimcheck state:\n{json.dumps(state, indent=2)}\n"
    )

    if prov == "claude-cli":
        exe = shutil.which("claude")
        if not exe:
            raise RuntimeError("`claude` CLI not found on PATH. Choose Anthropic/OpenAI/Gemini/Ollama or install Claude Code.")
        cmd = [exe, "-p"]
        if model:
            cmd.extend(["--model", model])
        # Use the user's claude.ai login by default unless they explicitly supplied an API key in the box.
        cli_env = dict(os.environ)
        if api_key:
            cli_env["ANTHROPIC_API_KEY"] = api_key
        else:
            cli_env.pop("ANTHROPIC_API_KEY", None)
            cli_env.pop("ANTHROPIC_AUTH_TOKEN", None)
        r = subprocess.run(cmd, input=full_prompt, capture_output=True, text=True, cwd=str(exp_root), env=cli_env, timeout=120)
        if r.returncode != 0:
            err = "\n".join(p.strip() for p in (r.stdout, r.stderr) if p and p.strip())[-600:]
            raise RuntimeError(f"claude CLI exited with status {r.returncode}: {err}")
        return (r.stdout or "").strip(), f"claude-cli:{model or 'default'}"

    if prov == "anthropic":
        mdl = model or os.environ.get("CLAIMCHECK_LLM_MODEL") or "claude-sonnet-4-20250514"
        key = api_key or os.environ.get("CLAIMCHECK_LLM_API_KEY") or os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            raise RuntimeError("Anthropic API key required (enter in API Key box or set ANTHROPIC_API_KEY).")
        endpoint = url or "https://api.anthropic.com/v1/messages"
        data = _propose._post_json(
            endpoint,
            {"model": mdl, "max_tokens": 1200, "messages": [{"role": "user", "content": full_prompt}]},
            {"x-api-key": key, "anthropic-version": "2023-06-01"},
        )
        blocks = data.get("content") or []
        text = "\n".join(str(b.get("text", "")) for b in blocks if isinstance(b, dict)).strip()
        return text or json.dumps(data, indent=2), f"anthropic:{mdl}"

    if prov in ("ollama", "openai"):
        default_mdl = "llama3.2" if prov == "ollama" else "gpt-4o-mini"
        default_ep = (
            "http://localhost:11434/v1/chat/completions"
            if prov == "ollama"
            else "https://api.openai.com/v1/chat/completions"
        )
        mdl = model or os.environ.get("CLAIMCHECK_LLM_MODEL") or default_mdl
        raw_ep = url or os.environ.get("CLAIMCHECK_LLM_URL") or default_ep
        endpoint = raw_ep if raw_ep.endswith("/chat/completions") else raw_ep.rstrip("/") + "/chat/completions"
        key = api_key or os.environ.get("CLAIMCHECK_LLM_API_KEY") or ("" if prov == "ollama" else os.environ.get("OPENAI_API_KEY", ""))
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        data = _propose._post_json(
            endpoint,
            {"model": mdl, "temperature": 0.2, "messages": [{"role": "user", "content": full_prompt}]},
            headers,
        )
        text = str(data["choices"][0]["message"]["content"]).strip()
        return text, f"{prov}:{mdl}"

    if prov == "gemini":
        mdl = model or os.environ.get("CLAIMCHECK_LLM_MODEL") or "gemini-2.5-flash"
        key = api_key or os.environ.get("CLAIMCHECK_LLM_API_KEY") or os.environ.get("GEMINI_API_KEY", "")
        if not key:
            raise RuntimeError("Gemini API key required (enter in API Key box or set GEMINI_API_KEY).")
        endpoint = url or f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={key}"
        data = _propose._post_json(endpoint, {"contents": [{"parts": [{"text": full_prompt}]}]}, {})
        text = str(data["candidates"][0]["content"]["parts"][0]["text"]).strip()
        return text, f"gemini:{mdl}"

    raise RuntimeError(f"unsupported provider: {prov!r}")


def _inject_pipeline_banner(cached_html: str) -> str:
    """Inject a 2s auto-refresh meta tag and PIPELINE RUNNING banner into cached HTML."""
    meta = "<meta http-equiv='refresh' content='2'>"
    banner = "<div class='banner-live'>PIPELINE RUNNING \u2014 auto-refreshing in 2s... (showing last completed snapshot)</div>"
    out = cached_html.replace("<head>", f"<head>{meta}", 1)
    if "<div class='wrap'>" in out:
        out = out.replace("<div class='wrap'>", f"<div class='wrap'>{banner}", 1)
    else:
        out = banner + out
    return out


def _pipeline_running_page(project_name: str) -> str:
    """Fallback 200 HTML page when Snakemake is mid-run and no cached HTML exists yet."""
    esc = html.escape(project_name)
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta http-equiv='refresh' content='2'>"
        f"<title>claimcheck :: {esc} (running)</title>"
        f"<style>{_CSS}</style></head><body><div class='wrap'>"
        f"<h1>claimcheck :: {esc}</h1>"
        "<div class='banner-live'>PIPELINE RUNNING \u2014 Adjudicating claims \u2014 auto-refreshing in 2s...</div>"
        "<section class='card'><div class='sub'>Snakemake is currently recomputing verdicts and figures. "
        "This page will reload automatically when <code>results/claims.json</code> is ready.</div></section>"
        "</div></body></html>\n"
    )


def _render_unbuilt_tutorial(target_root: Path, active_exp: str) -> str:
    """Bootstrap page when switching via ?exp=... to a sibling tutorial that has not run Snakemake yet."""
    nav = _render_tutorial_nav(target_root, http_mode=True)
    name = html.escape(target_root.name)
    exp_js = json.dumps(active_exp)
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>claimcheck :: {name} (not yet built)</title>"
        f"<style>{_CSS}</style></head><body><div class='wrap'>"
        + nav
        + f"<h1>claimcheck :: {name}</h1>"
        f"<div class='sub'>Directory: {html.escape(str(target_root))}</div>"
        "<section class='card'>"
        "<div class='nofig' style='margin-bottom:12px'><code>results/claims.json</code> has not been generated for this tutorial yet. "
        "Click below to execute <code>snakemake -c1 all</code> and render all claims, figures, and provenance artifacts.</div>"
        "<button type='button' id='btn-init-build'>[BUILD &amp; RUN SNAKEMAKE NOW]</button> "
        "<span id='init-status' class='sub' style='margin-left:8px'></span>"
        "<pre id='init-log' style='margin-top:10px;white-space:pre-wrap;font-size:12px;background:#030704;border:1px solid var(--line);padding:8px;display:none'></pre>"
        "</section>"
        f"<script>const EXP={exp_js};"
        "document.getElementById('btn-init-build').addEventListener('click',async(ev)=>{"
        "const btn=ev.target,st=document.getElementById('init-status'),lg=document.getElementById('init-log');"
        "btn.disabled=true;st.textContent='Running Snakemake (may take 10-35s)...';lg.style.display='block';lg.textContent='Building workflow...';"
        "try{const res=await fetch('/api/run-snakemake?exp='+encodeURIComponent(EXP),{method:'POST',headers:{'Content-Type':'application/json'},body:'{\"target\":\"all\"}'});"
        "const d=await res.json();"
        "if(!res.ok||!d.ok){st.textContent='Build failed.';lg.textContent=d.error||'error';btn.disabled=false;return;}"
        "st.textContent='Build complete! Loading dashboard...';lg.textContent=d.result.tail||'OK';setTimeout(()=>location.reload(),400);"
        "}catch(e){st.textContent='Failed.';lg.textContent=String(e);btn.disabled=false;}});"
        "</script></div></body></html>\n"
    )


def _resolve_active_exp(default_root: Path, query: str) -> tuple[Path, str]:
    qs = urllib.parse.parse_qs(query)
    exp_slug = (qs.get("exp") or [""])[0].strip()
    if not exp_slug:
        return default_root, ""
    allowed = {slug: path for slug, _, path, _ in discover_tutorials(default_root)}
    if exp_slug not in allowed:
        raise KeyError(f"unknown tutorial {exp_slug!r}")
    return allowed[exp_slug], exp_slug


def create_server(
    root: Path | str,
    port: int = 8765,
    host: str = "127.0.0.1",
) -> http.server.ThreadingHTTPServer:
    """Create the live dashboard HTTP server with lazy PNG serving and mid-pipeline recovery."""
    exp_root = Path(root).resolve()
    state_lock = threading.Lock()
    server_state: dict[str, str] = {}

    class _Handler(http.server.BaseHTTPRequestHandler):
        def _safe_write(self, body: bytes) -> None:
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _send_bytes(
            self,
            status: int,
            body: bytes,
            content_type: str,
            *,
            extra_headers: dict[str, str] | None = None,
            allow_gzip: bool = False,
        ) -> None:
            headers_out = dict(extra_headers or {})
            payload = body
            if allow_gzip:
                headers_out["Vary"] = "Accept-Encoding"
                accept_enc = self.headers.get("Accept-Encoding", "")
                if "gzip" in accept_enc.lower():
                    payload = gzip.compress(body, compresslevel=6)
                    headers_out["Content-Encoding"] = "gzip"
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            for hk, hv in headers_out.items():
                self.send_header(hk, hv)
            self.end_headers()
            self._safe_write(payload)

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self._send_bytes(status, body, "application/json; charset=utf-8")

        def _serve_claim_figure(self, rel_raw: str, target_fig_dir: Path) -> None:
            name = urllib.parse.unquote(rel_raw)
            if not name or "/" in name or "\\" in name or name in (".", ".."):
                self._send_bytes(404, b"Not found\n", "text/plain; charset=utf-8")
                return
            cand = (target_fig_dir / name).resolve()
            if cand.parent != target_fig_dir or cand.suffix.lower() != ".png" or not cand.is_file():
                self._send_bytes(404, b"Not found\n", "text/plain; charset=utf-8")
                return
            st = cand.stat()
            etag = f'"{st.st_mtime_ns:x}-{st.st_size:x}"'
            inm = self.headers.get("If-None-Match", "")
            inm_tokens = [tok.strip() for tok in inm.split(",") if tok.strip()]
            if etag in inm_tokens or "*" in inm_tokens:
                self.send_response(304)
                self.send_header("ETag", etag)
                self.send_header("Cache-Control", "public, max-age=3600")
                self.end_headers()
                return
            data = cand.read_bytes()
            self._send_bytes(
                200,
                data,
                "image/png",
                extra_headers={"ETag": etag, "Cache-Control": "public, max-age=3600"},
            )

        def do_GET(self) -> None:  # noqa: N802
            try:
                parsed = urllib.parse.urlsplit(self.path)
                route = parsed.path
                if route == "/favicon.ico":
                    self.send_response(204)
                    self.send_header("Content-Length", "0")
                    self.send_header("Cache-Control", "public, max-age=86400")
                    self.end_headers()
                    return
                try:
                    target_root, slug = _resolve_active_exp(exp_root, parsed.query)
                except KeyError as exc:
                    self._send_json(404, {"ok": False, "error": str(exc)})
                    return
                if route == "/api/status":
                    claims_path = target_root / "results" / "claims.json"
                    try:
                        st = claims_path.stat()
                        doc = json.loads(claims_path.read_text(encoding="utf-8"))
                        self._send_json(200, {
                            "ok": True,
                            "claims_mtime_ns": st.st_mtime_ns,
                            "n_claims": len(doc.get("relationships") or []),
                        })
                    except (FileNotFoundError, json.JSONDecodeError, OSError):
                        self._send_json(200, {
                            "ok": True,
                            "claims_mtime_ns": None,
                            "n_claims": 0,
                            "pipeline_running": True,
                        })
                    return
                if route.startswith("/figures/claims/"):
                    self._serve_claim_figure(
                        route[len("/figures/claims/"):],
                        (target_root / "figures" / "claims").resolve(),
                    )
                    return
                if route not in ("", "/", "/index.html", "/dashboard.html"):
                    self._send_bytes(404, b"Not found\n", "text/plain; charset=utf-8")
                    return
                with state_lock:
                    cached = server_state.get(slug)
                if slug and cached is None and not (target_root / "results" / "claims.json").is_file():
                    self._send_bytes(
                        200,
                        _render_unbuilt_tutorial(target_root, slug).encode("utf-8"),
                        "text/html; charset=utf-8",
                        extra_headers={"Cache-Control": "no-store"},
                        allow_gzip=True,
                    )
                    return
                try:
                    fresh_html = render(target_root, inline_figures=False, active_exp=slug)
                except (FileNotFoundError, json.JSONDecodeError, OSError):
                    fallback = (
                        _inject_pipeline_banner(cached)
                        if cached is not None
                        else _pipeline_running_page(target_root.name)
                    )
                    self._send_bytes(
                        200,
                        fallback.encode("utf-8"),
                        "text/html; charset=utf-8",
                        extra_headers={"Cache-Control": "no-store"},
                        allow_gzip=True,
                    )
                    return
                with state_lock:
                    server_state[slug] = fresh_html
                self._send_bytes(
                    200,
                    fresh_html.encode("utf-8"),
                    "text/html; charset=utf-8",
                    extra_headers={"Cache-Control": "no-cache"},
                    allow_gzip=True,
                )
            except Exception as exc:  # noqa: BLE001
                self.log_error("GET %s failed: %s", self.path, exc)
                err_html = (
                    "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
                    f"<title>claimcheck :: server error</title><style>{_CSS}</style></head>"
                    "<body><div class='wrap'><h1>claimcheck :: 500 internal error</h1>"
                    f"<section class='card'><pre style='margin:0;white-space:pre-wrap;color:var(--bad)'>"
                    f"{html.escape(str(exc))}</pre></section></div></body></html>\n"
                )
                self._send_bytes(500, err_html.encode("utf-8"), "text/html; charset=utf-8")

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            route = parsed.path.rstrip("/")
            try:
                target_root, _ = _resolve_active_exp(exp_root, parsed.query)
            except KeyError as exc:
                self._send_json(404, {"ok": False, "error": str(exc)})
                return
            if route == "/api/connect-mcp":
                try:
                    from claimcheck import mcp_server as _mcp
                    info = _mcp.connect_claude_mcp(target_root)
                    self._send_json(200, info)
                except Exception as exc:  # noqa: BLE001
                    self.log_error("POST /api/connect-mcp failed: %s", exc)
                    self._send_json(502, {"ok": False, "error": str(exc)})
                return
            if route == "/api/run-snakemake":
                try:
                    from claimcheck import mcp_server as _mcp
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    req = json.loads(raw.decode("utf-8"))
                    res = _mcp.call_tool(target_root, "claimcheck_run_snakemake", req)
                    self._send_json(200, {"ok": True, "result": res})
                except Exception as exc:  # noqa: BLE001
                    self.log_error("POST /api/run-snakemake failed: %s", exc)
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return
            if route != "/api/ask":
                self._send_json(404, {"ok": False, "error": f"unknown endpoint {self.path}"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                req = json.loads(raw.decode("utf-8"))
                prompt = str(req.get("prompt", "")).strip()
                if not prompt:
                    self._send_json(400, {"ok": False, "error": "prompt is empty"})
                    return
                reply, by = _ask_llm(
                    target_root,
                    provider=str(req.get("provider", "claude-cli")),
                    prompt=prompt,
                    model=str(req.get("model", "")),
                    url=str(req.get("url", "")),
                    api_key=str(req.get("api_key", "")),
                )
                self._send_json(200, {"ok": True, "by": by, "reply": reply})
            except Exception as exc:  # noqa: BLE001
                self.log_error("POST /api/ask failed: %s", exc)
                self._send_json(502, {"ok": False, "error": str(exc)})

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def log_error(self, format: str, *args: object) -> None:  # noqa: A002
            msg = format % args if args else format
            sys.stderr.write(f"[claimcheck.dashboard] ERROR {msg}\n")

    class _DashboardServer(http.server.ThreadingHTTPServer):
        request_queue_size = 128
        allow_reuse_address = True
        daemon_threads = True

    return _DashboardServer((host, port), _Handler)


def serve_dashboard(
    root: Path | str,
    port: int = 8765,
    open_browser: bool = False,
    host: str = "127.0.0.1",
) -> None:
    """Serve a live-rebuilding dashboard over HTTP so [REFRESH DASHBOARD] and [ASK LLM] work without CORS."""
    server = create_server(root, port=port, host=host)
    actual_port = server.server_address[1]
    display_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    url = f"http://{display_host}:{actual_port}/"
    print(f"live dashboard -> {url} (bound to {host}:{actual_port}, Ctrl+C to stop)")
    if open_browser:
        launch_browser(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m claimcheck.dashboard",
        description="Build or serve a self-contained HTML dashboard (figure + confidence interval per claim).",
    )
    ap.add_argument("root", type=Path, help="experiment directory containing results/claims.json")
    ap.add_argument("output", type=Path, nargs="?", help="output HTML path (default: <root>/results/dashboard.html)")
    ap.add_argument(
        "--open",
        dest="do_open",
        action="store_true",
        help="open the built dashboard in the default browser when a display is available",
    )
    ap.add_argument(
        "--serve",
        action="store_true",
        help="serve a live-rebuilding dashboard over http://<host>:<port>/",
    )
    ap.add_argument(
        "--host",
        default="127.0.0.1",
        help="bind address for --serve (default: 127.0.0.1; use 0.0.0.0 on remote VMs)",
    )
    ap.add_argument("--port", type=int, default=8765, help="port for --serve (default: 8765)")
    a = ap.parse_args(argv)
    out = build(a.root, a.output)
    print(f"dashboard -> {out}")
    if a.serve:
        serve_dashboard(a.root, port=a.port, open_browser=a.do_open, host=a.host)
        return 0
    if a.do_open:
        opened = open_dashboard(out)
        if not opened:
            print(f"open in browser: {out.resolve().as_uri()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
