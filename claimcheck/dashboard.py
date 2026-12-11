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
import csv
import functools
import glob
import gzip
import heapq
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
import time
import tomllib
import urllib.parse
import webbrowser
from collections.abc import Sequence
from datetime import datetime, timezone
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
.stage-hero{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:12px;margin-bottom:8px}
.stage-pct-big{font-family:"VT323","Share Tech Mono",ui-monospace,monospace;font-size:36px;line-height:1;color:var(--accent);text-shadow:var(--glow)}
.stage-bar-outer{display:block;width:100%;height:14px;border:1px solid var(--accent);background:#030804;margin:6px 0 12px}
.stage-bar-inner{display:block;height:100%;background:var(--accent)}
.stage-rail{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:8px;margin:10px 0 14px}
.stage-step{background:var(--panel);border:1px solid var(--line);padding:8px 10px;display:flex;flex-direction:column;gap:4px}
.stage-step-running{border-color:var(--accent)}
.stage-step-head{display:flex;justify-content:space-between;align-items:center;gap:6px;font-size:11.5px;font-weight:700}
.st-tag{display:inline-block;padding:1px 6px;font-size:10.5px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;border:1px solid var(--accent);color:var(--accent);white-space:nowrap}
.st-running{background:var(--accent);color:#050a06}
.st-queued{border-style:dashed;color:var(--fg)}
.st-not-started{border-color:var(--mut);color:var(--mut)}
.st-stopped,.st-stale{border-color:var(--warn);color:var(--warn)}
.pbar{display:block;height:8px;border:1px solid var(--mut);background:#030804;min-width:90px;margin-top:4px}
.pbar>i{display:block;height:100%;background:var(--accent)}
.sim-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:14px;margin:10px 0 18px}
.sim-card{background:var(--panel);border:1px solid var(--line);padding:10px 12px;display:flex;flex-direction:column;gap:8px}
.belief-svg-wrap{background:#030804;border:1px solid var(--line);padding:8px 10px;margin:8px 0 10px;overflow-x:auto}
.belief-svg{display:block;width:100%;height:auto;min-width:720px}
.belief-filter{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0 8px}
.belief-tab{padding:3px 9px;font-size:11.5px;border:1px solid var(--line);background:var(--panel);color:var(--mut);cursor:pointer;text-transform:uppercase;letter-spacing:.07em;font-weight:700;width:auto}
.belief-tab[aria-selected="true"],.belief-tab:hover{border-color:var(--accent);color:var(--accent);background:#091d0f}
.belief-node,.belief-edge{cursor:pointer;transition:opacity .12s linear}
.belief-dim{opacity:.15}
.belief-sel rect{stroke-width:2.6!important}
.belief-inspector{background:var(--panel);border:1px solid var(--line);border-left:3px solid var(--accent);padding:8px 12px;margin:0 0 12px;font-size:12.5px}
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
    "T005_cryptochrome_isoform_selectivity": "T005: Cryptochrome Selectivity",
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


def _belief_status_style(status: str) -> tuple[str, str, str]:
    """Return (stroke_color, dash_attr, stroke_width) for a belief or caveat status."""
    st = status.strip().lower()
    if st in ("measured", "published"):
        return "var(--ok)", "", "1.6"
    if st == "falsified":
        return "var(--bad)", "", "2.2"
    if st == "contested":
        return "var(--unv)", " stroke-dasharray='3 3'", "1.9"
    if st == "assumed":
        return "var(--unv)", " stroke-dasharray='6 3'", "1.7"
    if st == "untested":
        return "var(--unv)", " stroke-dasharray='4 4'", "1.8"
    if st == "reference":
        return "var(--fg)", "", "1.4"
    return "var(--mut)", "", "1.2"


def _trunc_svg(text: str, max_chars: int) -> str:
    s = " ".join(str(text).split())
    if len(s) <= max_chars:
        return s
    return s[: max(4, max_chars - 2)].rstrip() + ".."


def _render_belief_graph_svg(
    belief: dict[str, Any],
    claim_anchors: dict[str, str],
    caveat_rows: list[tuple[str, str, str, str, str]],
) -> str:
    """Render an interactive stdlib-only Phosphor-Matrix SVG directed belief and caveat graph."""
    raw_nodes = [n for n in (belief.get("nodes") or []) if isinstance(n, dict) and str(n.get("id") or "").strip()]
    raw_claims = [c for c in (belief.get("claims") or []) if isinstance(c, dict)]
    if not raw_nodes and not raw_claims and not caveat_rows:
        return ""

    node_map: dict[str, dict[str, str]] = {}
    node_order: list[str] = []
    for n in raw_nodes:
        nid = str(n.get("id")).strip()
        if nid not in node_map:
            node_map[nid] = {
                "id": nid,
                "kind": str(n.get("kind") or "method"),
                "label": str(n.get("label") or nid),
            }
            node_order.append(nid)

    edges: list[dict[str, str]] = []
    for bc in raw_claims:
        sub = str(bc.get("subject") or "").strip()
        obj = str(bc.get("object") or "").strip()
        pred = str(bc.get("predicate") or "depends_on").strip()
        if not sub or not obj:
            continue
        for endpoint in (sub, obj):
            if endpoint not in node_map:
                node_map[endpoint] = {"id": endpoint, "kind": "node", "label": endpoint}
                node_order.append(endpoint)
        ref = str(bc.get("recomputed_from") or bc.get("tested_by") or "").strip()
        edges.append({
            "sub": sub,
            "pred": pred,
            "obj": obj,
            "status": str(bc.get("status") or "by_construction").strip(),
            "ev": str(bc.get("evidence") or "").strip(),
            "note": str(bc.get("note") or "").strip(),
            "ref": ref,
            "anchor": claim_anchors.get(ref, "") if ref else "",
        })

    rests_on_map: dict[str, list[str]] = {}
    raw_ro = belief.get("rests_on")
    if isinstance(raw_ro, dict):
        for art, targets in raw_ro.items():
            art_id = str(art).strip()
            t_list = [targets] if isinstance(targets, str) else (list(targets) if isinstance(targets, list) else [])
            clean_t: list[str] = []
            for t in t_list:
                tid = str(t).strip()
                if not tid:
                    continue
                if tid not in node_map:
                    node_map[tid] = {"id": tid, "kind": "node", "label": tid}
                    node_order.append(tid)
                if tid not in clean_t:
                    clean_t.append(tid)
            if art_id and clean_t:
                rests_on_map[art_id] = clean_t

    art_caveats: dict[str, list[tuple[str, str, str, str]]] = {}
    for art, st, triple, ref, why in caveat_rows:
        art_id = str(art).strip()
        if not art_id or art_id == "-":
            continue
        art_caveats.setdefault(art_id, []).append((st, triple, ref, why))
        if art_id not in rests_on_map:
            inferred_sub = triple.split("--", 1)[0].strip() if "--" in triple else ""
            if inferred_sub and inferred_sub in node_map:
                rests_on_map[art_id] = [inferred_sub]

    prio = {
        "falsified": 5,
        "contested": 4,
        "untested": 3,
        "assumed": 2,
        "measured": 1,
        "published": 1,
        "by_construction": 0,
    }
    no_doubt_preds = {"supersedes", "is_invalidated_by", "dominates_error_of", "displaces_ranking_more_than"}
    node_st: dict[str, str] = {}
    for e in edges:
        st = e["status"]
        pred = e["pred"]
        if pred == "is_precondition_of":
            bearers = [e["obj"]]
            if e["sub"] not in node_st and st in ("measured", "published"):
                node_st[e["sub"]] = st
        elif pred == "shares_approximation_with":
            bearers = [e["sub"], e["obj"]]
        elif pred in no_doubt_preds:
            bearers = []
            if e["sub"] not in node_st and st in ("measured", "published", "by_construction"):
                node_st[e["sub"]] = st
        else:
            bearers = [e["sub"]]
        for b in bearers:
            if prio.get(st, 0) > prio.get(node_st.get(b, ""), -1):
                node_st[b] = st

    connected_set: set[str] = set()
    for e in edges:
        connected_set.add(e["sub"])
        connected_set.add(e["obj"])
    for t_list in rests_on_map.values():
        connected_set.update(t_list)

    if not connected_set:
        connected_nids = node_order[:12]
        connected_set = set(connected_nids)
    else:
        connected_nids = [nid for nid in node_order if nid in connected_set]
    isolated_nids = [nid for nid in node_order if nid not in connected_set]

    raw_rank: dict[str, int] = {nid: 0 for nid in connected_nids}
    constraints: list[tuple[str, str]] = []
    for e in edges:
        sub, obj, pred = e["sub"], e["obj"], e["pred"]
        if sub == obj:
            continue
        if pred == "is_precondition_of":
            constraints.append((sub, obj))
        elif pred != "shares_approximation_with":
            constraints.append((obj, sub))

    n_relax = max(1, min(len(connected_nids), 8))
    for _ in range(n_relax):
        changed = False
        for left_id, right_id in constraints:
            if left_id in raw_rank and right_id in raw_rank:
                cand = min(3, raw_rank[left_id] + 1)
                if cand > raw_rank[right_id]:
                    raw_rank[right_id] = cand
                    changed = True
        if not changed:
            break

    if len(set(raw_rank.values())) == 1 and len(connected_nids) > 1 and not constraints:
        kind_col = {
            "reference": 0, "parameter": 0, "quantity": 0,
            "condition": 1, "representation": 1,
            "method": 2, "strategy": 3,
        }
        for nid in connected_nids:
            raw_rank[nid] = kind_col.get(node_map[nid]["kind"], 1)

    used_ranks = sorted(set(raw_rank.values())) or [0]
    rank_remap = {r: idx for idx, r in enumerate(used_ranks)}
    cols: dict[int, list[str]] = {idx: [] for idx in range(len(used_ranks))}
    for nid in connected_nids:
        cols[rank_remap[raw_rank[nid]]].append(nid)

    has_arts = bool(rests_on_map)
    n_node_cols = len(used_ranks)
    n_cols = n_node_cols + (1 if has_arts else 0)
    svg_w = 1160
    pad_x = 24
    box_w = 198 if n_cols >= 5 else (228 if n_cols == 4 else (268 if n_cols == 3 else (314 if n_cols == 2 else 360)))
    box_h = 58
    row_step = 78
    top_pad = 68
    bot_pad = 24

    if n_cols == 1:
        col_x = [(svg_w - box_w) / 2.0]
    else:
        span_x = svg_w - 2 * pad_x - box_w
        col_x = [pad_x + span_x * ci / (n_cols - 1) for ci in range(n_cols)]

    max_rows = max([len(v) for v in cols.values()] + ([len(rests_on_map)] if has_arts else [1]))
    dag_h = max(210, top_pad + max_rows * row_step + bot_pad)

    iso_cols = 4
    iso_rows = math.ceil(len(isolated_nids) / iso_cols) if isolated_nids else 0
    iso_band_h = (36 + iso_rows * 44 + 10) if iso_rows else 0
    svg_h = dag_h + iso_band_h

    pos: dict[str, tuple[float, float]] = {}
    col_index_of: dict[str, int] = {}
    for ci, nlist in cols.items():
        m = len(nlist)
        avail_h = dag_h - top_pad - bot_pad - box_h
        for i, nid in enumerate(nlist):
            y = top_pad + avail_h / 2.0 if m <= 1 else top_pad + avail_h * i / (m - 1)
            pos[nid] = (col_x[ci], y)
            col_index_of[nid] = ci

    art_pos: dict[str, tuple[float, float]] = {}
    art_list = list(rests_on_map.keys())
    if has_arts:
        aci = n_cols - 1
        m = len(art_list)
        avail_h = dag_h - top_pad - bot_pad - box_h
        for i, art_id in enumerate(art_list):
            y = top_pad + avail_h / 2.0 if m <= 1 else top_pad + avail_h * i / (m - 1)
            art_pos[art_id] = (col_x[aci], y)

    header_sets = {
        1: ["01 BELIEF NODES"],
        2: ["01 FOUNDATIONS & REFERENCES", "02 DEPENDENT METHODS & CLAIMS"],
        3: ["01 FOUNDATIONS & REFERENCES", "02 CONDITIONS & APPROXIMATIONS", "03 METHODS & STRATEGIES"],
        4: ["01 FOUNDATIONS & REFERENCES", "02 CONDITIONS & PARAMETERS", "03 METHODS & ESTIMATORS", "04 CAMPAIGN STRATEGIES"],
    }
    col_headers = list(header_sets.get(n_node_cols, [f"0{i+1} LAYER {i+1}" for i in range(n_node_cols)]))
    if has_arts:
        col_headers.append(f"0{n_cols} DELIVERED ARTEFACTS")

    max_id_chars = max(18, int(box_w / 7.1) - 2)
    max_lbl_chars = max(22, int(box_w / 6.3) - 2)

    svg: list[str] = [
        f"<svg xmlns='http://www.w3.org/2000/svg' class='belief-svg' id='belief-graph-svg' "
        f"width='{svg_w}' height='{svg_h}' viewBox='0 0 {svg_w} {svg_h}' "
        "role='img' aria-label='Directed belief and caveat propagation graph'>",
        # Legend strip
        "<g font-size='10' fill='var(--mut)'>"
        "<text x='24' y='18' fill='var(--accent)' font-weight='700'>STATUS KEY:</text>"
        "<line x1='112' y1='14' x2='136' y2='14' stroke='var(--ok)' stroke-width='2'/>"
        "<text x='142' y='18' fill='var(--ok)'>measured / published</text>"
        "<line x1='292' y1='14' x2='316' y2='14' stroke='var(--bad)' stroke-width='2.2'/>"
        "<text x='322' y='18' fill='var(--bad)'>falsified (propagates caveat)</text>"
        "<line x1='520' y1='14' x2='544' y2='14' stroke='var(--unv)' stroke-width='1.8' stroke-dasharray='5 3'/>"
        "<text x='550' y='18' fill='var(--unv)'>assumed / contested / untested</text>"
        "<line x1='768' y1='14' x2='792' y2='14' stroke='var(--mut)' stroke-width='1.4'/>"
        "<text x='798' y='18' fill='var(--mut)'>by_construction</text>"
        "<rect x='920' y='7' width='16' height='12' fill='var(--card)' stroke='var(--fg)' stroke-width='1.2'/>"
        "<rect x='922.5' y='9.5' width='11' height='7' fill='none' stroke='var(--line)' stroke-width='0.9'/>"
        "<text x='942' y='18' fill='var(--fg)'>artefact (rests_on)</text>"
        "</g>",
        "<line x1='24' y1='26' x2='1136' y2='26' stroke='var(--line)' stroke-width='1'/>",
    ]

    for ci, head in enumerate(col_headers):
        cx = col_x[ci] + box_w / 2.0
        svg.append(
            f"<text x='{cx:.1f}' y='45' text-anchor='middle' font-size='10.5' fill='var(--accent)' "
            f"font-weight='700'>{html.escape(head)}</text>"
            f"<line x1='{col_x[ci]:.1f}' y1='51' x2='{col_x[ci] + box_w:.1f}' y2='51' "
            "stroke='var(--line)' stroke-width='1'/>"
        )

    # 1. Draw belief claim directed edges (subject --predicate--> object)
    for idx, e in enumerate(edges):
        sub, obj = e["sub"], e["obj"]
        if sub not in pos or obj not in pos:
            continue
        x1, y1 = pos[sub]
        x2, y2 = pos[obj]
        col, dash, sw = _belief_status_style(e["status"])
        dy = ((idx % 5) - 2) * 4.5
        col_span = abs(col_index_of.get(obj, 0) - col_index_of.get(sub, 0))
        arch_y = (-42.0 if idx % 2 == 0 else 42.0) if (col_span >= 2 and abs(y1 - y2) < 34.0) else 0.0

        if abs(x2 - x1) < 6.0:
            side_right = (x1 + box_w + 120.0) < svg_w
            sx = x1 + box_w if side_right else x1
            ex = x2 + box_w if side_right else x2
            sy = y1 + box_h / 2.0
            ey = y2 + box_h / 2.0
            off = (34.0 + (idx % 3) * 14.0) * (1.0 if side_right else -1.0)
            tip_x = ex + (7.0 if side_right else -7.0)
            path_d = f"M {sx:.1f},{sy:.1f} C {sx + off:.1f},{sy:.1f} {ex + off:.1f},{ey:.1f} {tip_x:.1f},{ey:.1f}"
            if side_right:
                arrow = f"{ex:.1f},{ey:.1f} {ex + 8.0:.1f},{ey - 4.2:.1f} {ex + 8.0:.1f},{ey + 4.2:.1f}"
            else:
                arrow = f"{ex:.1f},{ey:.1f} {ex - 8.0:.1f},{ey - 4.2:.1f} {ex - 8.0:.1f},{ey + 4.2:.1f}"
            lx, ly = sx + off * 0.82, (sy + ey) / 2.0
        elif x2 > x1:
            sx, sy = x1 + box_w, y1 + box_h / 2.0 + dy
            ex, ey = x2, y2 + box_h / 2.0 + dy
            mx = (sx + ex) / 2.0
            path_d = (
                f"M {sx:.1f},{sy:.1f} "
                f"C {mx:.1f},{sy + arch_y:.1f} {mx:.1f},{ey + arch_y:.1f} {ex - 7.0:.1f},{ey:.1f}"
            )
            arrow = f"{ex:.1f},{ey:.1f} {ex - 8.0:.1f},{ey - 4.2:.1f} {ex - 8.0:.1f},{ey + 4.2:.1f}"
            lx, ly = mx, (sy + ey) / 2.0 + arch_y * 0.72 + ((idx % 3) - 1) * 7.0
        else:
            sx, sy = x1, y1 + box_h / 2.0 + dy
            ex, ey = x2 + box_w, y2 + box_h / 2.0 + dy
            mx = (sx + ex) / 2.0
            path_d = (
                f"M {sx:.1f},{sy:.1f} "
                f"C {mx:.1f},{sy + arch_y:.1f} {mx:.1f},{ey + arch_y:.1f} {ex + 7.0:.1f},{ey:.1f}"
            )
            arrow = f"{ex:.1f},{ey:.1f} {ex + 8.0:.1f},{ey - 4.2:.1f} {ex + 8.0:.1f},{ey + 4.2:.1f}"
            lx, ly = mx, (sy + ey) / 2.0 + arch_y * 0.72 + ((idx % 3) - 1) * 7.0

        pred_lbl = _trunc_svg(e["pred"], 22)
        pw = max(56.0, len(pred_lbl) * 5.9 + 12.0)
        tip_txt = f"{sub} --{e['pred']}--> {obj} [{e['status']}]"
        if e["ref"]:
            tip_txt += f" (tested by {e['ref']})"
        if e["ev"] or e["note"]:
            tip_txt += f": {e['note'] or e['ev']}"
        svg.append(
            f"<g class='belief-edge' data-status='{html.escape(e['status'])}' "
            f"data-sub='{html.escape(sub)}' data-obj='{html.escape(obj)}' "
            f"data-pred='{html.escape(e['pred'])}' data-ref='{html.escape(e['ref'])}' "
            f"data-anchor='{html.escape(e['anchor'])}' "
            f"data-ev='{html.escape(e['ev'])}' data-note='{html.escape(e['note'])}' "
            "tabindex='0' role='button'>"
            f"<path d='{path_d}' fill='none' stroke='{col}' stroke-width='{sw}' opacity='0.88'{dash}/>"
            f"<polygon points='{arrow}' fill='{col}'/>"
            f"<rect x='{lx - pw / 2.0:.1f}' y='{ly - 8.5:.1f}' width='{pw:.1f}' height='15' "
            f"fill='#040c06' stroke='{col}' stroke-width='0.9' opacity='0.94'/>"
            f"<text x='{lx:.1f}' y='{ly + 2.5:.1f}' text-anchor='middle' font-size='9.2' "
            f"fill='{col}' font-weight='700'>{html.escape(pred_lbl)}</text>"
            f"<title>{html.escape(tip_txt)}</title></g>"
        )

    # 2. Draw rests_on edges to delivered artefacts (node <--rests_on-- artefact, caveat flow left->right)
    for art_id, targets in rests_on_map.items():
        if art_id not in art_pos:
            continue
        ax, ay = art_pos[art_id]
        cavs = art_caveats.get(art_id, [])
        n_fals = sum(1 for st, *_ in cavs if st == "falsified")
        n_open = sum(1 for st, *_ in cavs if st != "falsified")
        ast = "falsified" if n_fals > 0 else ("assumed" if n_open > 0 else "measured")
        col, _, _ = _belief_status_style(ast)
        for t_idx, tid in enumerate(targets):
            if tid not in pos:
                continue
            nx, ny = pos[tid]
            sx, sy = nx + box_w, ny + box_h / 2.0
            ex, ey = ax, ay + box_h / 2.0 + ((t_idx % 3) - 1) * 5.0
            mx = (sx + ex) / 2.0
            path_d = f"M {sx:.1f},{sy:.1f} C {mx:.1f},{sy:.1f} {mx:.1f},{ey:.1f} {ex - 7.0:.1f},{ey:.1f}"
            arrow = f"{ex:.1f},{ey:.1f} {ex - 8.0:.1f},{ey - 4.0:.1f} {ex - 8.0:.1f},{ey + 4.0:.1f}"
            why_summary = "; ".join(f"[{st}] {tr}" for st, tr, _, _ in cavs[:3]) or "0 propagated caveats"
            svg.append(
                f"<g class='belief-edge' data-status='{html.escape(ast)}' "
                f"data-sub='{html.escape(art_id)}' data-obj='{html.escape(tid)}' "
                "data-pred='rests_on' data-ref='' data-anchor='' "
                f"data-ev='{html.escape(why_summary)}' data-note='Delivered artefact dependency' "
                "tabindex='0' role='button'>"
                f"<path d='{path_d}' fill='none' stroke='{col}' stroke-width='1.4' "
                "stroke-dasharray='3 3' opacity='0.82'/>"
                f"<polygon points='{arrow}' fill='{col}'/>"
                f"<title>{html.escape(art_id)} rests_on {html.escape(tid)} ({html.escape(why_summary)})</title></g>"
            )

    # 3. Draw connected belief nodes
    for nid in connected_nids:
        x, y = pos[nid]
        ninfo = node_map[nid]
        kind = ninfo["kind"]
        default_st = "reference" if kind == "reference" else "by_construction"
        st = node_st.get(nid, default_st)
        col, dash, sw = _belief_status_style(st)
        id_txt = _trunc_svg(nid, max_id_chars)
        lbl_txt = _trunc_svg(ninfo["label"], max_lbl_chars)
        svg.append(
            f"<g class='belief-node' data-nid='{html.escape(nid)}' "
            f"data-kind='{html.escape(kind)}' data-status='{html.escape(st)}' "
            f"data-label='{html.escape(ninfo['label'])}' tabindex='0' role='button'>"
            f"<rect x='{x:.1f}' y='{y:.1f}' width='{box_w}' height='{box_h}' "
            f"fill='var(--card)' stroke='{col}' stroke-width='{sw}'{dash}/>"
            f"<text x='{x + 8:.1f}' y='{y + 16:.1f}' font-size='10.8' fill='{col}' "
            f"font-weight='700'>{html.escape(id_txt)}</text>"
            f"<text x='{x + 8:.1f}' y='{y + 31:.1f}' font-size='9.3' fill='var(--mut)'>"
            f"{html.escape(kind)} &middot; {html.escape(st)}</text>"
            f"<text x='{x + 8:.1f}' y='{y + 46:.1f}' font-size='9.3' fill='var(--fg)'>"
            f"{html.escape(lbl_txt)}</text>"
            f"<title>{html.escape(nid)} ({html.escape(kind)}, {html.escape(st)}): {html.escape(ninfo['label'])}</title></g>"
        )

    # 4. Draw delivered artefact double-bordered boxes
    for art_id in art_list:
        x, y = art_pos[art_id]
        cavs = art_caveats.get(art_id, [])
        n_fals = sum(1 for st, *_ in cavs if st == "falsified")
        n_open = sum(1 for st, *_ in cavs if st != "falsified")
        ast = "falsified" if n_fals > 0 else ("assumed" if n_open > 0 else "measured")
        col, _, sw = _belief_status_style(ast)
        cav_tag = (
            f"{n_fals} falsified, {n_open} open caveat(s)"
            if (n_fals or n_open)
            else "0 propagated caveats"
        )
        art_short = _trunc_svg(art_id, max_id_chars)
        targets_lbl = _trunc_svg("rests_on: " + ", ".join(rests_on_map[art_id]), max_lbl_chars)
        svg.append(
            f"<g class='belief-node' data-nid='{html.escape(art_id)}' "
            f"data-kind='artefact' data-status='{html.escape(ast)}' "
            f"data-label='{html.escape(cav_tag + ' | ' + targets_lbl)}' tabindex='0' role='button'>"
            f"<rect x='{x:.1f}' y='{y:.1f}' width='{box_w}' height='{box_h}' "
            f"fill='var(--card)' stroke='{col}' stroke-width='{sw}'/>"
            f"<rect x='{x + 3.5:.1f}' y='{y + 3.5:.1f}' width='{box_w - 7.0:.1f}' height='{box_h - 7.0:.1f}' "
            f"fill='none' stroke='var(--line)' stroke-width='1'/>"
            f"<text x='{x + 9:.1f}' y='{y + 17:.1f}' font-size='10.6' fill='{col}' "
            f"font-weight='700'>{html.escape(art_short)}</text>"
            f"<text x='{x + 9:.1f}' y='{y + 32:.1f}' font-size='9.3' fill='{col}'>"
            f"artefact &middot; {html.escape(_trunc_svg(cav_tag, max_lbl_chars - 6))}</text>"
            f"<text x='{x + 9:.1f}' y='{y + 46:.1f}' font-size='9.2' fill='var(--mut)'>"
            f"{html.escape(targets_lbl)}</text>"
            f"<title>Artefact {html.escape(art_id)} [{html.escape(cav_tag)}] ({html.escape(targets_lbl)})</title></g>"
        )

    # 5. Optional compact band for isolated declared nodes
    if isolated_nids:
        band_y = dag_h + 6.0
        svg.append(
            f"<line x1='24' y1='{band_y:.1f}' x2='1136' y2='{band_y:.1f}' stroke='var(--line)' stroke-width='1'/>"
            f"<text x='24' y='{band_y + 18:.1f}' font-size='10' fill='var(--mut)' font-weight='700'>"
            f"UNLINKED DECLARED NODES ({len(isolated_nids)}):</text>"
        )
        iso_w = 266.0
        iso_h = 36.0
        iso_gap = (svg_w - 48.0 - iso_cols * iso_w) / max(1, iso_cols - 1)
        for idx, nid in enumerate(isolated_nids):
            r_i, c_i = divmod(idx, iso_cols)
            ix = 24.0 + c_i * (iso_w + iso_gap)
            iy = band_y + 26.0 + r_i * 44.0
            ninfo = node_map[nid]
            svg.append(
                f"<g class='belief-node' data-nid='{html.escape(nid)}' "
                f"data-kind='{html.escape(ninfo['kind'])}' data-status='by_construction' "
                f"data-label='{html.escape(ninfo['label'])}' tabindex='0' role='button'>"
                f"<rect x='{ix:.1f}' y='{iy:.1f}' width='{iso_w:.1f}' height='{iso_h:.1f}' "
                "fill='var(--card)' stroke='var(--line)' stroke-width='1'/>"
                f"<text x='{ix + 7:.1f}' y='{iy + 15:.1f}' font-size='10' fill='var(--fg)' font-weight='700'>"
                f"{html.escape(_trunc_svg(nid, 30))}</text>"
                f"<text x='{ix + 7:.1f}' y='{iy + 28:.1f}' font-size='9' fill='var(--mut)'>"
                f"{html.escape(ninfo['kind'])}: {html.escape(_trunc_svg(ninfo['label'], 30))}</text>"
                f"<title>{html.escape(nid)} ({html.escape(ninfo['kind'])}): {html.escape(ninfo['label'])}</title></g>"
            )

    svg.append("</svg>")

    st_counts: dict[str, int] = {}
    for e in edges:
        st_counts[e["status"]] = st_counts.get(e["status"], 0) + 1

    filter_btns = [
        f"<button type='button' class='belief-tab' aria-selected='true' data-bst='all'>All ({len(edges)})</button>",
        f"<button type='button' class='belief-tab' aria-selected='false' data-bst='measured'>Measured ({st_counts.get('measured', 0) + st_counts.get('published', 0)})</button>",
        f"<button type='button' class='belief-tab' aria-selected='false' data-bst='falsified'>Falsified ({st_counts.get('falsified', 0)})</button>",
        f"<button type='button' class='belief-tab' aria-selected='false' data-bst='assumed'>Assumed / Contested ({st_counts.get('assumed', 0) + st_counts.get('contested', 0)})</button>",
        f"<button type='button' class='belief-tab' aria-selected='false' data-bst='untested'>Untested ({st_counts.get('untested', 0)})</button>",
    ]

    return (
        "<div id='belief-graph-panel'>"
        "<div class='sub'><strong>Directed Belief &amp; Caveat Propagation Graph</strong> "
        "(click any node, artefact, or directed edge to inspect provenance and jump to its adjudicated claim card)</div>"
        "<div class='belief-filter' id='belief-filter-bar'>" + "".join(filter_btns) + "</div>"
        "<div class='belief-svg-wrap'>" + "".join(svg) + "</div>"
        "<div class='belief-inspector' id='belief-inspector'>"
        "Click any node, delivered artefact, or directed edge above to inspect belief triples, propagated caveats, and linked claim verdicts."
        "</div>"
        "</div>"
    )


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

    svg_graph_html = _render_belief_graph_svg(belief, claim_anchors, caveat_rows)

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
            bcls = "v-agrees" if st in ("measured", "published") else ("v-refuted" if st == "falsified" else "v-unverifiable")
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

    derived_src = str(belief.get("_derived_from") or "").strip()
    heading_src = derived_src if derived_src else "results/belief.json"
    heading_title = (
        f"Belief &amp; Claim Provenance Graph ({html.escape(heading_src)})"
        if derived_src
        else "Belief Propagation Graph (results/belief.json)"
    )
    export_doc = {k: v for k, v in belief.items() if not str(k).startswith("_")}
    full_json = html.escape(json.dumps(export_doc, indent=2))
    return (
        f"<h2 id='sec-belief'>{heading_title}</h2>"
        "<section class='card'>"
        "<div class='meta'>"
        f"<span>NODES: {len(nodes)}</span>"
        f"<span>BELIEF CLAIMS: {len(bclaims)}</span>"
        f"<span>CAVEATS: {len(caveat_rows)}</span>"
        f"<span>OPEN ASSUMPTIONS: {len(open_qs)}</span>"
        "</div>"
        + svg_graph_html
        + cav_html
        + rel_html
        + "<details style='margin-top:8px'><summary style='cursor:pointer;color:var(--mut)'>"
        f"Inspect full belief graph JSON ({html.escape(heading_src)})</summary>"
        "<pre style='margin:8px 0 0;white-space:pre-wrap;max-height:420px;overflow:auto;"
        f"font-size:12px;background:#030704;border:1px solid var(--line);padding:8px'>{full_json}</pre>"
        "</details></section>"
    )


def _has_belief_content(doc: dict[str, Any] | None) -> bool:
    if not isinstance(doc, dict):
        return False
    return bool(
        doc.get("nodes")
        or doc.get("claims")
        or doc.get("caveats")
        or doc.get("deliveries")
        or doc.get("rests_on")
    )


def _derive_provenance_belief(
    root: Path,
    ctx_doc: dict[str, Any],
    claims: dict[str, Any],
) -> dict[str, Any]:
    """Derive a stdlib belief and provenance DAG when [belief] is not yet authored in context.toml."""
    proj_raw = str(
        claims.get("project")
        or ((ctx_doc.get("project") or {}).get("name") if isinstance(ctx_doc.get("project"), dict) else "")
        or root.name
    ).strip() or "project"
    rels = [r for r in (claims.get("relationships") or []) if isinstance(r, dict)]
    if not rels:
        return {
            "_derived_from": "starter context.toml (awaiting first adjudicated claim)",
            "nodes": [
                {
                    "id": "declared_datasets",
                    "kind": "reference",
                    "label": "Declared input datasets in context.toml",
                },
                {
                    "id": "preregistered_claims",
                    "kind": "condition",
                    "label": "Pre-registered [[relationships]] claims and controls",
                },
            ],
            "claims": [
                {
                    "subject": "preregistered_claims",
                    "predicate": "depends_on",
                    "object": "declared_datasets",
                    "status": "untested",
                    "evidence": "Run Snakemake to adjudicate claims and populate verdicts.",
                    "note": "",
                    "recomputed_from": "",
                }
            ],
            "rests_on": {f"{proj_raw}_verdicts": ["preregistered_claims"]},
            "open_questions": [
                {
                    "subject": "preregistered_claims",
                    "predicate": "depends_on",
                    "object": "declared_datasets",
                    "status": "untested",
                }
            ],
            "caveats": [
                {
                    "artefact": f"{proj_raw}_verdicts",
                    "rests_on": ["preregistered_claims"],
                    "claim": "preregistered_claims --depends_on--> declared_datasets",
                    "status": "untested",
                    "recomputed_from": "",
                    "why": "No adjudicated claims exist yet in results/claims.json.",
                }
            ],
        }

    ds_meta: dict[str, str] = {}
    claims_ds = claims.get("datasets")
    if isinstance(claims_ds, dict):
        for dsid, dinfo in claims_ds.items():
            if isinstance(dinfo, dict):
                origin = str(dinfo.get("origin") or "dataset")
                rows = dinfo.get("rows")
                row_s = f", {rows} rows" if rows is not None else ""
                ds_meta[str(dsid)] = f"{dsid} ({origin}{row_s})"
    for dspec in ctx_doc.get("datasets") or []:
        if isinstance(dspec, dict) and dspec.get("id"):
            dsid = str(dspec["id"])
            if dsid not in ds_meta:
                origin = str(dspec.get("origin") or "declared")
                ds_meta[dsid] = f"{dsid} ({origin})"

    ordered_rels = sorted(
        enumerate(rels),
        key=lambda pair: (
            0 if pair[1].get("verdict") == "refuted" else (1 if _is_control(pair[1]) else 2),
            pair[0],
        ),
    )
    selected = [r for _, r in ordered_rels[:12]]

    nodes: list[dict[str, str]] = []
    seen_nodes: set[str] = set()

    def _add_node(nid: str, kind: str, label: str) -> None:
        if nid and nid not in seen_nodes:
            seen_nodes.add(nid)
            nodes.append({"id": nid, "kind": kind, "label": label})

    bclaims: list[dict[str, str]] = []
    caveats: list[dict[str, Any]] = []
    open_qs: list[dict[str, str]] = []
    primary_nids: list[str] = []
    control_nids: list[str] = []
    art_name = f"{proj_raw}_verdicts"

    for idx, r in enumerate(selected):
        cid = str(r.get("id") or f"claim_{idx + 1}")
        is_ctl = _is_control(r)
        n_kind = "condition" if is_ctl else "method"
        stmt = _claim_statement(r)
        _add_node(cid, n_kind, stmt)
        if is_ctl:
            control_nids.append(cid)
        else:
            primary_nids.append(cid)

        x_ds = str(r.get("x_dataset") or str(r.get("x") or "").split(".", 1)[0] or "").strip()
        y_ds = str(r.get("y_dataset") or str(r.get("y") or "").split(".", 1)[0] or "").strip()
        ds_targets = [d for d in dict.fromkeys([x_ds, y_ds]) if d]
        if not ds_targets:
            ds_targets = ["declared_inputs"]
            ds_meta.setdefault("declared_inputs", "Declared project inputs")

        verdict = str(r.get("verdict") or "unverifiable").strip().lower()
        st = "measured" if verdict == "agrees" else ("falsified" if verdict == "refuted" else "untested")
        pred = "is_validated_against" if is_ctl else "depends_on"
        why = str(r.get("why") or verdict)

        for dsid in ds_targets[:2]:
            ds_nid = f"data:{dsid}" if dsid == cid else dsid
            _add_node(ds_nid, "reference", ds_meta.get(dsid, f"Dataset {dsid}"))
            triple = f"{cid} --{pred}--> {ds_nid}"
            bclaims.append({
                "claim": triple,
                "subject": cid,
                "predicate": pred,
                "object": ds_nid,
                "status": st,
                "evidence": why,
                "note": "",
                "recomputed_from": cid,
            })
            if st == "untested":
                open_qs.append({
                    "claim": triple,
                    "subject": cid,
                    "predicate": pred,
                    "object": ds_nid,
                    "status": st,
                })
            if st in ("falsified", "untested") and (not is_ctl or st == "falsified"):
                caveats.append({
                    "artefact": art_name,
                    "rests_on": [cid],
                    "claim": triple,
                    "status": st,
                    "recomputed_from": cid,
                    "why": why,
                })

    rests_targets = primary_nids if primary_nids else control_nids
    src_note = "auto-derived from context.toml + results/claims.json"
    if len(rels) > len(selected):
        src_note += f"; {len(selected)} of {len(rels)} claims shown"
    return {
        "_derived_from": src_note,
        "nodes": nodes,
        "claims": bclaims,
        "rests_on": {art_name: rests_targets} if rests_targets else {},
        "open_questions": open_qs,
        "caveats": caveats,
    }


def _resolve_belief_graph(root: Path, claims: dict[str, Any]) -> dict[str, Any] | None:
    """Load explicit belief graph (live from [belief] or results/belief.json), or derive provenance DAG."""
    belief_path = root / "results" / "belief.json"
    disk_belief: dict[str, Any] | None = None
    if belief_path.is_file():
        try:
            loaded = json.loads(belief_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                disk_belief = loaded
        except (OSError, json.JSONDecodeError):
            disk_belief = None

    ctx_path = root / "context.toml"
    ctx_doc: dict[str, Any] | None = None
    if ctx_path.is_file():
        try:
            ctx_doc = tomllib.loads(ctx_path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError):
            ctx_doc = None

    if isinstance(ctx_doc, dict) and isinstance(ctx_doc.get("belief"), dict) and ctx_doc["belief"]:
        try:
            from claimcheck import belief as _belief

            live_doc = _belief.BeliefGraph.from_project(root).report()
            if _has_belief_content(live_doc):
                return live_doc
        except Exception:  # noqa: BLE001
            if _has_belief_content(disk_belief):
                return disk_belief

    if _has_belief_content(disk_belief):
        return disk_belief

    if isinstance(ctx_doc, dict):
        return _derive_provenance_belief(root, ctx_doc, claims)

    return None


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


_NO_STAGE_ETA = "no ETA: no finished task to measure"


def _fmt_hms(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(seconds):
        return "-"
    total_s = max(0, int(round(seconds)))
    days, rem = divmod(total_s, 86400)
    hrs, rem = divmod(rem, 3600)
    mins, secs = divmod(rem, 60)
    return (f"{days}d " if days else "") + f"{hrs}:{mins:02d}:{secs:02d}"


def _fmt_local_stamp(epoch: float | None) -> str:
    if epoch is None or not math.isfinite(epoch):
        return ""
    return datetime.fromtimestamp(epoch).strftime("%Y-%m-%d %H:%M")


def _fmt_local_clock(epoch: float | None) -> str:
    if epoch is None or not math.isfinite(epoch):
        return ""
    return datetime.fromtimestamp(epoch).strftime("%H:%M")


def _parse_iso_epoch(raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        f = float(raw)
        return f if math.isfinite(f) else None
    text = str(raw).strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _makespan_seconds(running_rem: list[float], queued_durations: list[float], slots: int) -> float:
    n_slots = max(int(slots or 0), len(running_rem), 1)
    workers = [max(0.0, float(r)) for r in running_rem] + [0.0] * (n_slots - len(running_rem))
    heapq.heapify(workers)
    for dur in queued_durations:
        earliest = heapq.heappop(workers)
        heapq.heappush(workers, earliest + max(0.0, float(dur)))
    return max(workers) if workers else 0.0


def _resolve_glob(base: Path, pattern: str) -> list[Path]:
    pat = pattern if os.path.isabs(pattern) else str(base / pattern)
    return [Path(p) for p in sorted(glob.glob(pat))]


def _extract_receipt_seconds(doc: dict[str, Any]) -> float | None:
    for key in ("wall_seconds", "elapsed_seconds", "elapsed_s", "seconds", "runtime_seconds"):
        val = _finite_float(doc.get(key))
        if val is not None and val > 0:
            return val
    calls = doc.get("calls")
    if isinstance(calls, list):
        secs = [_finite_float(c.get("seconds")) for c in calls if isinstance(c, dict)]
        valid = [x for x in secs if x is not None and x > 0]
        if valid:
            return float(sum(valid))
    return None


def _count_csv_data_rows(csv_path: Path) -> int:
    try:
        with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader, None)
            if header is None:
                return 0
            return sum(1 for row in reader if row)
    except OSError:
        return 0


def _state_tag_html(state: str) -> str:
    norm = str(state or "not started").strip().lower()
    cls_map = {
        "done": "st-done",
        "running": "st-running",
        "queued": "st-queued",
        "not started": "st-not-started",
        "stopped": "st-stopped",
        "stale": "st-stale",
    }
    cls = cls_map.get(norm, "st-not-started")
    return f"<span class='st-tag {cls}'>{html.escape(norm.upper())}</span>"


def _pbar_html(pct: float, label: str) -> str:
    clamped = max(0.0, min(100.0, float(pct)))
    return (
        f"<span class='pbar' role='img' aria-label='{html.escape(label)}'>"
        f"<i style='width:{clamped:.1f}%'></i></span>"
    )


def _locate_stages_source(root: Path, stages_path: Path | None = None) -> Path | None:
    if stages_path is not None:
        cand = Path(stages_path).resolve()
        return cand if cand.is_file() else None
    for rel in ("results/campaign_status.json", "stages.toml"):
        cand = root / rel
        if cand.is_file():
            return cand
    return None


def _evaluate_toml_stages(root: Path, toml_path: Path, *, now: float | None = None) -> dict[str, Any]:
    now_ts = time.time() if now is None else float(now)
    cfg = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    raw_camp = cfg.get("campaign")
    camp: dict[str, Any] = raw_camp if isinstance(raw_camp, dict) else {}
    raw_stages = cfg.get("stages") or cfg.get("stage") or []
    records: list[dict[str, Any]] = []

    for idx, st in enumerate(raw_stages, start=1):
        if not isinstance(st, dict):
            continue
        sid = str(st.get("id") or f"stage_{idx:02d}")
        label = str(st.get("label") or sid)
        purpose = str(st.get("purpose") or st.get("description") or "")
        when_start = str(st.get("when_start") or st.get("starts_when") or "")
        planned_budget = str(st.get("planned_budget") or "")
        unit = str(st.get("unit") or "tasks")
        slots = max(1, int(st.get("concurrency") or 1))

        outputs = [str(p) for p in (st.get("outputs") or [])]
        matched_outputs: list[Path] = []
        all_outputs_present = bool(outputs)
        for pat in outputs:
            hits = _resolve_glob(root, pat)
            if hits:
                matched_outputs.extend(hits)
            else:
                all_outputs_present = False

        receipt_Durs: list[float] = []
        receipt_mtimes: list[float] = []
        receipt_glob = str(st.get("task_receipts_glob") or "")
        if receipt_glob:
            for rpath in _resolve_glob(root, receipt_glob):
                try:
                    receipt_mtimes.append(rpath.stat().st_mtime)
                    rdoc = json.loads(rpath.read_text(encoding="utf-8"))
                    dur = _extract_receipt_seconds(rdoc) if isinstance(rdoc, dict) else None
                    if dur is not None:
                        receipt_Durs.append(dur)
                except (OSError, json.JSONDecodeError):
                    continue

        done_glob = str(st.get("done_glob") or "")
        done_files = _resolve_glob(root, done_glob) if done_glob else []

        total_tasks = int(st.get("total_tasks") or 0)
        tasks_file_raw = str(st.get("tasks_file") or "")
        if tasks_file_raw:
            tf = Path(tasks_file_raw) if os.path.isabs(tasks_file_raw) else (root / tasks_file_raw)
            if tf.is_file():
                lines = [ln.strip() for ln in tf.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
                has_hdr = bool(st.get("tasks_file_header", False))
                total_tasks = max(0, len(lines) - (1 if has_hdr and lines else 0))
        if total_tasks <= 0:
            total_tasks = max(len(outputs), 1)

        if done_glob:
            done_tasks = min(len(done_files), total_tasks)
        elif receipt_glob and receipt_mtimes:
            done_tasks = min(len(receipt_mtimes), total_tasks)
        elif outputs:
            done_tasks = total_tasks if all_outputs_present else min(
                sum(1 for pat in outputs if _resolve_glob(root, pat)), total_tasks
            )
        else:
            done_tasks = 0

        running_glob = str(st.get("running_glob") or "")
        running_files = _resolve_glob(root, running_glob) if running_glob else []
        n_running = len(running_files)
        queued_flag = bool(st.get("queued_file")) and any(
            _resolve_glob(root, str(st.get("queued_file")))
        )

        receipt_epoch: float | None = None
        if st.get("receipt"):
            rp = Path(str(st["receipt"])) if os.path.isabs(str(st["receipt"])) else (root / str(st["receipt"]))
            if rp.is_file():
                try:
                    rdoc2 = json.loads(rp.read_text(encoding="utf-8"))
                    if isinstance(rdoc2, dict):
                        receipt_epoch = _parse_iso_epoch(rdoc2.get("written_utc") or rdoc2.get("start_utc"))
                    if receipt_epoch is None:
                        receipt_epoch = rp.stat().st_mtime
                except (OSError, json.JSONDecodeError):
                    pass

        all_times = [
            t
            for t in (
                [receipt_epoch]
                + receipt_mtimes
                + [p.stat().st_mtime for p in matched_outputs if p.exists()]
                + [p.stat().st_mtime for p in done_files if p.exists()]
                + [p.stat().st_mtime for p in running_files if p.exists()]
            )
            if t is not None
        ]
        start_epoch = min(all_times) if all_times else None
        end_epoch = max(all_times) if all_times else None

        if (all_outputs_present and done_tasks >= total_tasks) or (done_tasks >= total_tasks > 0 and (done_glob or receipt_glob)):
            state = "done"
            done_tasks = total_tasks
        elif n_running > 0:
            state = "running"
        elif queued_flag:
            state = "queued"
        elif done_tasks > 0:
            state = "stopped"
        else:
            state = "not started"

        pct = 100.0 if state == "done" else (100.0 * done_tasks / total_tasks if total_tasks > 0 else 0.0)
        rem_total = max(0, total_tasks - done_tasks)
        eta_info: dict[str, Any] | None = None
        if state in ("running", "queued") and rem_total > 0:
            if receipt_Durs:
                mean_s = sum(receipt_Durs) / len(receipt_Durs)
                min_s = min(receipt_Durs)
                max_s = max(receipt_Durs)
                act_run = min(max(n_running, 1 if state == "running" else 0), rem_total)
                act_q = max(0, rem_total - act_run)
                rem_s = _makespan_seconds([mean_s] * act_run, [mean_s] * act_q, slots)
                low_s = _makespan_seconds([min_s] * act_run, [min_s] * act_q, slots)
                high_s = _makespan_seconds([max_s] * act_run, [max_s] * act_q, slots)
                eta_info = {
                    "eta_epoch": now_ts + rem_s,
                    "low_epoch": now_ts + low_s,
                    "high_epoch": now_ts + high_s,
                    "seconds": rem_s,
                    "basis": (
                        f"Measured {mean_s:.1f} s/task over {len(receipt_Durs)} finished {unit} "
                        f"(range {min_s:.1f} to {max_s:.1f} s) across {slots} slot(s)."
                    ),
                }
            else:
                eta_info = {"eta_epoch": None, "reason": _NO_STAGE_ETA, "basis": _NO_STAGE_ETA}

        sources = [s for s in ([receipt_glob, done_glob, tasks_file_raw] + outputs) if s]
        records.append({
            "id": sid,
            "label": label,
            "group": str(st.get("group") or ""),
            "state": state,
            "pct": pct,
            "done": done_tasks,
            "total": total_tasks,
            "unit": unit,
            "start_text": _fmt_local_stamp(start_epoch) if start_epoch is not None else "",
            "when_start": when_start,
            "end_text": _fmt_local_stamp(end_epoch) if (state == "done" and end_epoch is not None) else "",
            "eta": eta_info,
            "planned_budget": planned_budget,
            "purpose": purpose,
            "experiment": str(st.get("experiment") or ""),
            "results_csv": str(st.get("results_csv") or ""),
            "sources": sources,
        })

    return {
        "title": str(camp.get("title") or camp.get("name") or root.name),
        "summary": str(camp.get("summary") or ""),
        "source_path": str(toml_path),
        "stages": records,
    }


def _normalize_status_json_stages(root: Path, json_path: Path) -> dict[str, Any]:
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    for idx, st in enumerate(doc.get("timeline") or [], start=1):
        if not isinstance(st, dict):
            continue
        state = str(st.get("state") or "not started")
        raw_prog = st.get("progress")
        prog: dict[str, Any] = raw_prog if isinstance(raw_prog, dict) else {}
        done_raw = prog.get("done")
        tot_raw = prog.get("total")
        if isinstance(done_raw, (int, float)) and isinstance(tot_raw, (int, float)) and tot_raw > 0:
            done_n = int(done_raw)
            tot_n = int(tot_raw)
            pct = 100.0 if state == "done" else max(0.0, min(100.0, 100.0 * float(done_n) / float(tot_n)))
        else:
            done_n = 1 if state == "done" else 0
            tot_n = 1
            pct = 100.0 if state == "done" else 0.0
        records.append({
            "id": str(st.get("id") or f"stage_{idx:02d}"),
            "label": str(st.get("label") or f"Stage {idx}"),
            "group": str(st.get("group") or ""),
            "state": state,
            "pct": pct,
            "done": done_n,
            "total": tot_n,
            "unit": str(prog.get("unit") or "tasks"),
            "start_text": str(st.get("start_text") or ""),
            "when_start": str(st.get("when_start") or st.get("blocked_on") or ""),
            "end_text": str(st.get("end_text") or ""),
            "eta": st.get("eta") if isinstance(st.get("eta"), dict) else None,
            "planned_budget": str(st.get("planned_budget") or ""),
            "purpose": str(st.get("purpose") or st.get("detail") or ""),
            "experiment": str(st.get("experiment") or ""),
            "results_csv": str(st.get("results_csv") or ""),
            "sources": [str(x) for x in (st.get("sources") or [])],
        })
    return {
        "title": str(doc.get("title") or root.name),
        "summary": str(doc.get("summary") or ""),
        "source_path": str(json_path),
        "stages": records,
    }


def load_stage_progress(
    root: Path,
    *,
    stages_path: Path | None = None,
    now: float | None = None,
) -> dict[str, Any] | None:
    src = _locate_stages_source(root, stages_path)
    if src is None:
        return None
    if src.suffix.lower() == ".json":
        return _normalize_status_json_stages(root, src)
    return _evaluate_toml_stages(root, src, now=now)


def _render_stage_eta_html(st: dict[str, Any]) -> str:
    state = str(st.get("state") or "not started")
    if state == "done":
        end_t = str(st.get("end_text") or "")
        return f"<span>{html.escape(end_t)} (finished)</span>" if end_t else "<span>finished</span>"
    eta = st.get("eta")
    budget = str(st.get("planned_budget") or "")
    budget_note = f"<div class='sub' style='margin:2px 0 0'>planned budget: {html.escape(budget)}</div>" if budget else ""
    if isinstance(eta, dict):
        eta_ep = _finite_float(eta.get("eta_epoch"))
        if eta_ep is not None:
            eta_txt = str(eta.get("eta_text") or _fmt_local_stamp(eta_ep))
            low_ep = _finite_float(eta.get("low_epoch"))
            high_ep = _finite_float(eta.get("high_epoch"))
            rem_s = _finite_float(eta.get("seconds"))
            rng = (
                f" (range {_fmt_local_clock(low_ep)} to {_fmt_local_clock(high_ep)}, in {_fmt_hms(rem_s)})"
                if (low_ep is not None and high_ep is not None)
                else (f" (in {_fmt_hms(rem_s)})" if rem_s is not None else "")
            )
            basis = str(eta.get("basis") or "")
            basis_div = f"<div class='sub' style='margin:2px 0 0'>{html.escape(basis)}</div>" if basis else ""
            return f"<strong>ETA {html.escape(eta_txt)}</strong>{html.escape(rng)}{basis_div}"
        reason = str(eta.get("reason") or _NO_STAGE_ETA)
        return f"<span style='color:var(--warn)'>{html.escape(reason)}</span>{budget_note}"
    if state in ("running", "queued"):
        return f"<span style='color:var(--warn)'>{html.escape(_NO_STAGE_ETA)}</span>{budget_note}"
    return f"<span class='sub'>{html.escape(_NO_STAGE_ETA)}</span>{budget_note}"


def _render_stage_progress_section(stage_doc: dict[str, Any] | None) -> str:
    if not stage_doc or not stage_doc.get("stages"):
        return ""
    stages: list[dict[str, Any]] = stage_doc["stages"]
    n_stages = len(stages)
    n_done_stages = sum(1 for s in stages if s.get("state") == "done")
    n_run_stages = sum(1 for s in stages if s.get("state") == "running")
    n_queued_stages = sum(1 for s in stages if s.get("state") == "queued")
    tot_units = sum(max(1, int(s.get("total") or 1)) for s in stages)
    done_units = sum(min(int(s.get("done") or 0), max(1, int(s.get("total") or 1))) for s in stages)
    overall_pct = 100.0 * float(done_units) / float(tot_units) if tot_units > 0 else 0.0

    # Overall ETA is reported ONLY if every unfinished stage already carries a measured eta_epoch.
    unfinished = [s for s in stages if s.get("state") != "done"]
    if not unfinished:
        overall_eta_str = "ALL STAGES FINISHED"
    elif all(isinstance(s.get("eta"), dict) and _finite_float(s["eta"].get("eta_epoch")) is not None for s in unfinished):
        latest_ep = max(float(s["eta"]["eta_epoch"]) for s in unfinished)
        overall_eta_str = f"OVERALL ETA {_fmt_local_stamp(latest_ep)}"
    else:
        overall_eta_str = "no overall ETA: waiting for finished tasks in unstarted stages"

    rail_cards: list[str] = []
    table_rows: list[str] = []
    for idx, s in enumerate(stages, start=1):
        sid = str(s.get("id") or f"s{idx}")
        label = str(s.get("label") or sid)
        state = str(s.get("state") or "not started")
        pct = float(s.get("pct") or 0.0)
        done_n = int(s.get("done") or 0)
        tot_n = int(s.get("total") or 1)
        unit = str(s.get("unit") or "tasks")
        start_txt = str(s.get("start_text") or "")
        when_start = str(s.get("when_start") or "")
        start_cell = (
            html.escape(start_txt)
            if start_txt
            else (f"<span class='sub'>Starts: {html.escape(when_start)}</span>" if when_start else "<span class='sub'>not started</span>")
        )
        step_cls = "stage-step stage-step-running" if state == "running" else "stage-step"
        short_eta = (
            "finished"
            if state == "done"
            else (
                f"ETA {s['eta'].get('eta_text') or _fmt_local_stamp(_finite_float(s['eta'].get('eta_epoch')))}"
                if (isinstance(s.get("eta"), dict) and _finite_float(s["eta"].get("eta_epoch")) is not None)
                else (f"Starts: {when_start}" if when_start else _NO_STAGE_ETA)
            )
        )
        rail_cards.append(
            f"<a href='#stage-row-{html.escape(sid)}' class='{step_cls}' style='color:inherit;text-decoration:none'>"
            "<div class='stage-step-head'>"
            f"<span>[{idx:02d}] {html.escape(label)}</span>"
            f"{_state_tag_html(state)}"
            "</div>"
            f"{_pbar_html(pct, f'{pct:.1f}%')}"
            f"<div class='sub' style='margin:2px 0 0'>{pct:.1f}% ({done_n}/{tot_n} {html.escape(unit)})</div>"
            f"<div class='sub' style='margin:0;font-size:11.5px'>{html.escape(short_eta)}</div>"
            "</a>"
        )

        purpose = str(s.get("purpose") or "")
        srcs = ", ".join(str(x) for x in (s.get("sources") or []))
        detail_html = html.escape(purpose)
        if srcs:
            detail_html += f"<div class='sub' style='margin:2px 0 0;font-size:11px;word-break:break-all'>files: {html.escape(srcs)}</div>"
        table_rows.append(
            f"<tr id='stage-row-{html.escape(sid)}'>"
            f"<td><strong>[{idx:02d}] {html.escape(label)}</strong></td>"
            f"<td>{_state_tag_html(state)}</td>"
            f"<td><strong>{pct:.1f}%</strong> ({done_n} of {tot_n} {html.escape(unit)}){_pbar_html(pct, label)}</td>"
            f"<td>{start_cell}</td>"
            f"<td>{_render_stage_eta_html(s)}</td>"
            f"<td>{detail_html}</td>"
            "</tr>"
        )

    summary_txt = str(stage_doc.get("summary") or "")
    summary_div = f"<div class='sub' style='margin-bottom:8px'>{html.escape(summary_txt)}</div>" if summary_txt else ""
    return (
        "<h2 id='sec-stages'>Campaign Stage Progress &amp; Live ETAs</h2>"
        "<section class='card' id='panel-stages'>"
        "<div class='stage-hero'>"
        f"<div class='stage-pct-big'>{overall_pct:.1f}% COMPLETE</div>"
        "<div class='sub'>"
        f"<strong>{n_done_stages} of {n_stages} stages done</strong> &middot; "
        f"{done_units} of {tot_units} stage units finished &middot; "
        f"{n_run_stages} running &middot; {n_queued_stages} queued &middot; "
        f"{html.escape(overall_eta_str)}"
        "</div></div>"
        f"{summary_div}"
        "<div class='stage-bar-outer' role='progressbar' "
        f"aria-valuenow='{overall_pct:.1f}' aria-valuemin='0' aria-valuemax='100'>"
        f"<i class='stage-bar-inner' style='width:{max(0.0, min(100.0, overall_pct)):.1f}%'></i></div>"
        "<div class='stage-rail'>" + "".join(rail_cards) + "</div>"
        "<div class='table-wrap'><table><thead><tr>"
        "<th>Stage</th><th>State</th><th>% Completion</th><th>Started / When Starts</th>"
        "<th>Finished / Live ETA</th><th>Purpose &amp; Watched Files</th>"
        "</tr></thead><tbody>" + "".join(table_rows) + "</tbody></table></div>"
        f"<div class='sub' style='margin:4px 0 0;font-size:11.5px'>Stage manifest: {html.escape(str(stage_doc.get('source_path', '')))}</div>"
        "</section>"
    )


def _discover_sim_figures(root: Path, stage_doc: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Find non-claim simulation PNGs + .commentary.md descriptions in `root` and linked stage experiments."""
    exp_roots: list[tuple[str, Path]] = [(root.name, root)]
    seen_dirs = {root.resolve()}
    if stage_doc:
        for s in stage_doc.get("stages") or []:
            exp_raw = str(s.get("experiment") or "").strip()
            if not exp_raw:
                continue
            ep = (Path(exp_raw) if os.path.isabs(exp_raw) else (root / exp_raw)).resolve()
            if ep.is_dir() and ep not in seen_dirs:
                seen_dirs.add(ep)
                exp_roots.append((ep.name, ep))

    items: list[dict[str, Any]] = []
    for exp_name, eroot in exp_roots:
        fdir = eroot / "figures"
        if not fdir.is_dir():
            continue
        claims_dir = (fdir / "claims").resolve()
        for png in sorted(fdir.rglob("*.png")):
            rpng = png.resolve()
            if claims_dir in rpng.parents:
                continue
            md = png.with_suffix(".commentary.md")
            desc = ""
            if md.is_file():
                raw_md = md.read_text(encoding="utf-8", errors="replace").strip()
                desc = re.sub(r"^\s*#[^\n]*\n+", "", raw_md).strip()
            try:
                mtime = rpng.stat().st_mtime
                mtime_ns = rpng.stat().st_mtime_ns
            except OSError:
                continue
            items.append({
                "exp": exp_name,
                "name": str(png.relative_to(fdir)),
                "png_path": rpng,
                "commentary_path": str(md) if md.is_file() else "",
                "description": desc,
                "mtime": mtime,
                "mtime_ns": mtime_ns,
            })
    items.sort(key=lambda x: (-float(x["mtime"]), str(x["exp"]), str(x["name"])))
    return items


#: Automatic recency retention window for latest results (6 hours = 21,600 seconds).
_LATEST_WINDOW_HOURS = 6
_LATEST_WINDOW_S = _LATEST_WINDOW_HOURS * 3600


def _fmt_age_short(seconds: float) -> str:
    mins = int(max(0.0, seconds) // 60)
    return f"{mins // 60}h {mins % 60}m" if mins >= 60 else f"{mins}m"


def _render_sim_results_section(
    root: Path,
    stage_doc: dict[str, Any] | None,
    *,
    inline_figures: bool,
    active_exp: str = "",
    now: float | None = None,
) -> str:
    now_ts = time.time() if now is None else float(now)
    cutoff_ts = now_ts - float(_LATEST_WINDOW_S)
    sim_figs = _discover_sim_figures(root, stage_doc)
    stage_rows_raw: list[tuple[float, str, dict[str, Any]]] = []
    latest_items: list[tuple[float, str]] = []

    if stage_doc:
        seen_exps: set[Path] = set()
        for s in stage_doc.get("stages") or []:
            exp_raw = str(s.get("experiment") or "").strip()
            csv_raw = str(s.get("results_csv") or "").strip()
            if not exp_raw and not csv_raw:
                continue
            ep = (Path(exp_raw) if os.path.isabs(exp_raw) else (root / exp_raw)).resolve() if exp_raw else root
            if exp_raw and ep in seen_exps:
                continue
            if exp_raw:
                seen_exps.add(ep)
            cjson = ep / "results" / "claims.json"
            ctoml = ep / "context.toml"
            n_decl = 0
            if ctoml.is_file():
                try:
                    n_decl = len(tomllib.loads(ctoml.read_text(encoding="utf-8")).get("relationships") or [])
                except (OSError, tomllib.TOMLDecodeError):
                    n_decl = 0
            ag = rf = uv = adj = 0
            c_mtime = 0.0
            if cjson.is_file():
                try:
                    c_mtime = float(cjson.stat().st_mtime)
                    cdoc = json.loads(cjson.read_text(encoding="utf-8"))
                    vd = cdoc.get("verdicts") or {}
                    ag = int(vd.get("agrees") or 0)
                    rf = int(vd.get("refuted") or 0)
                    uv = int(vd.get("unverifiable") or 0)
                    adj = len(cdoc.get("relationships") or [])
                except (OSError, json.JSONDecodeError):
                    pass
            csv_note = "-"
            if csv_raw:
                cp = Path(csv_raw) if os.path.isabs(csv_raw) else (root / csv_raw)
                if cp.is_file():
                    csv_note = f"{_count_csv_data_rows(cp):,} rows ({cp.name})"
                    try:
                        c_mtime = max(c_mtime, float(cp.stat().st_mtime))
                    except OSError:
                        pass
                else:
                    csv_note = f"pending ({cp.name})"
            exp_label = ep.name if exp_raw else str(s.get("id", ""))
            rec_tag = ""
            if c_mtime >= cutoff_ts:
                rem_s = (c_mtime + _LATEST_WINDOW_S) - now_ts
                exp_sec = int(c_mtime + _LATEST_WINDOW_S)
                rec_tag = f" <span class='st-tag' data-expires='{exp_sec}'>LATEST &lt;6H ({_fmt_age_short(rem_s)} left)</span>"
                latest_items.append((
                    c_mtime,
                    f"<li data-expires='{exp_sec}'><code>{html.escape(exp_label)}</code> "
                    f"({html.escape(str(s.get('label', '')))}): "
                    f"<strong>{adj}/{n_decl}</strong> adjudicated "
                    f"[<span class='v-agrees'>{ag}</span> / <span class='v-refuted'>{rf}</span> / <span class='v-unverifiable'>{uv}</span>], "
                    f"{html.escape(csv_note)} &middot; updated {html.escape(_fmt_local_stamp(c_mtime))} "
                    f"(stays in latest for {html.escape(_fmt_age_short(rem_s))})</li>",
                ))
            row_html = (
                "<tr>"
                f"<td><code>{html.escape(exp_label)}</code>{rec_tag}</td>"
                f"<td>{html.escape(str(s.get('label', '')))}</td>"
                f"<td>{adj} / {n_decl}</td>"
                f"<td><span class='v-agrees'>{ag}</span> / <span class='v-refuted'>{rf}</span> / <span class='v-unverifiable'>{uv}</span></td>"
                f"<td>{html.escape(csv_note)}</td>"
                f"<td class='sub'>{html.escape(str(ep))}</td>"
                "</tr>"
            )
            stage_rows_raw.append((c_mtime, row_html, s))

    stage_rows_raw.sort(key=lambda t: -t[0])
    stage_summaries = [r_html for _, r_html, _ in stage_rows_raw]

    for idx, item in enumerate(sim_figs):
        mt = float(item["mtime"])
        if mt >= cutoff_ts:
            rem_s = (mt + _LATEST_WINDOW_S) - now_ts
            exp_sec = int(mt + _LATEST_WINDOW_S)
            latest_items.append((
                mt,
                f"<li data-expires='{exp_sec}'><a href='#sim-fig-{idx}'><code>{html.escape(str(item['exp']))}/{html.escape(str(item['name']))}</code></a> "
                f"&middot; figure drawn {html.escape(_fmt_local_stamp(mt))} "
                f"(stays in latest for {html.escape(_fmt_age_short(rem_s))})</li>",
            ))

    if not sim_figs and not stage_summaries:
        return ""

    latest_items.sort(key=lambda t: -t[0])
    if latest_items:
        latest_html = (
            "<div id='latest-6h-panel' style='border:1px solid var(--accent);background:var(--panel);padding:10px 12px;margin-bottom:12px'>"
            f"<div class='panel-kicker'><span>LATEST RESULTS (LAST {_LATEST_WINDOW_HOURS} HOURS, ORDERED BY RECENCY)</span>"
            f"<span id='latest-6h-count'>{len(latest_items)} active item(s) &middot; auto-expire after {_LATEST_WINDOW_HOURS}h</span></div>"
            "<ul id='latest-6h-list' style='margin:8px 0 0 18px;padding:0;font-size:12.5px'>"
            + "".join(li for _, li in latest_items)
            + "</ul></div>"
        )
    else:
        latest_html = (
            "<div id='latest-6h-panel' style='border:1px solid var(--line);background:var(--panel);padding:8px 12px;margin-bottom:12px'>"
            f"<div class='sub' style='margin:0'>No new stage results or figures in the last {_LATEST_WINDOW_HOURS} hours. "
            f"New outputs appear here automatically sorted by recency and remain for {_LATEST_WINDOW_HOURS} hours.</div></div>"
        )

    tbl_html = ""
    if stage_summaries:
        tbl_html = (
            "<div class='table-wrap'><table><thead><tr>"
            "<th>Experiment</th><th>Stage</th><th>Adjudicated / Declared</th>"
            "<th>Agrees / Refuted / Unverifiable</th><th>Simulation Table</th><th>Directory</th>"
            "</tr></thead><tbody>" + "".join(stage_summaries) + "</tbody></table></div>"
        )

    fig_cards: list[str] = []
    for idx, item in enumerate(sim_figs):
        png_p: Path = item["png_path"]
        alt = html.escape(f"{item['exp']}/{item['name']}")
        if inline_figures:
            img_src = _inline_png(png_p)
        else:
            exp_q = f"&exp={urllib.parse.quote(active_exp)}" if active_exp else ""
            img_src = f"/figures/sim/{idx}.png?v={item['mtime_ns']}{exp_q}"
        desc = str(item["description"] or "No companion .commentary.md description written yet.")
        mt = float(item["mtime"])
        in_6h = mt >= cutoff_ts
        exp_attr = f" data-expires='{int(mt + _LATEST_WINDOW_S)}'" if in_6h else ""
        rec_badge = (
            f" &middot; <span class='st-tag'{exp_attr}>LATEST &lt;6H</span>"
            if in_6h
            else ""
        )
        fig_cards.append(
            f"<div class='sim-card' id='sim-fig-{idx}'>"
            "<div class='panel-kicker'>"
            f"<span>{html.escape(str(item['exp']))}{rec_badge}</span>"
            f"<span>{html.escape(_fmt_local_stamp(mt))}</span>"
            "</div>"
            f"<div class='figbox'><img src='{img_src}' alt='{alt}' loading='lazy' decoding='async'></div>"
            f"<div><strong>{html.escape(str(item['name']))}</strong></div>"
            f"<div class='commentary'>{html.escape(desc)}</div>"
            f"<div class='commentary-prov'>Source: {html.escape(str(png_p))}</div>"
            "</div>"
        )
    grid_html = f"<div class='sim-grid'>{''.join(fig_cards)}</div>" if fig_cards else ""
    return (
        "<h2 id='sec-sim-results'>Simulation Figures, Results &amp; Descriptions</h2>"
        "<section class='card'>"
        f"{latest_html}"
        f"{tbl_html}"
        f"{grid_html}"
        "</section>"
    )


def render(
    root: Path | str,
    *,
    inline_figures: bool = True,
    active_exp: str = "",
    stages_path: Path | str | None = None,
) -> str:
    """Build the HTML dashboard string for one claimcheck directory.

    `inline_figures=True` (default) embeds PNGs as `data:image/png;base64,...` so
    `build()` writes a single portable HTML file. `inline_figures=False` (used by
    `create_server` in `--serve` mode) emits lightweight `/figures/claims/<name>?v=...`
    URLs for fast live refreshes.
    """
    root = Path(root).resolve()
    sp = Path(stages_path).resolve() if stages_path is not None else None
    stage_doc = load_stage_progress(root, stages_path=sp)
    claims_path = root / "results" / "claims.json"
    if claims_path.is_file():
        claims = json.loads(claims_path.read_text(encoding="utf-8"))
    elif stage_doc is not None:
        claims = {"project": stage_doc.get("title") or root.name, "verdicts": {}, "relationships": []}
    else:
        raise FileNotFoundError(f"no verdicts file at {claims_path}; run `claimcheck.relate` first")

    fig_index: dict[str, dict[str, Any]] = {}
    idx_path = root / "figures" / "claims" / "index.json"
    if idx_path.is_file():
        raw_idx = json.loads(idx_path.read_text(encoding="utf-8"))
        entries = raw_idx if isinstance(raw_idx, list) else raw_idx.get("figures", [])
        for entry in entries:
            if isinstance(entry, dict) and entry.get("id"):
                fig_index[str(entry["id"])] = entry

    belief = _resolve_belief_graph(root, claims)

    proposals_path = root / "results" / "proposals.json"
    proposals_doc = json.loads(proposals_path.read_text(encoding="utf-8")) if proposals_path.is_file() else None
    if proposals_doc is not None:
        proposals_list = proposals_doc.get("questions") or []
    elif claims_path.is_file():
        from claimcheck import propose as _propose
        proposals_list = _propose.extract_questions(root)
    else:
        proposals_list = []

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
        "(function(){const bp=document.getElementById('belief-graph-panel');if(!bp)return;"
        "const escH=(s)=>String(s||'').replace(/[&<>\"']/g,(c)=>({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;',\"'\":'&#39;'}[c]));"
        "const ins=document.getElementById('belief-inspector');"
        "const defIns=ins?ins.innerHTML:'';"
        "const edges=Array.from(bp.querySelectorAll('.belief-edge'));"
        "const nodes=Array.from(bp.querySelectorAll('.belief-node'));"
        "const fbar=document.getElementById('belief-filter-bar');"
        "const badgeCls=(st)=>st==='measured'||st==='published'?'v-agrees':(st==='falsified'?'v-refuted':'v-unverifiable');"
        "if(fbar){fbar.querySelectorAll('button[data-bst]').forEach((btn)=>{"
        "btn.addEventListener('click',()=>{"
        "fbar.querySelectorAll('button[data-bst]').forEach((b)=>b.setAttribute('aria-selected',String(b===btn)));"
        "const st=btn.dataset.bst||'all';const act=new Set();"
        "edges.forEach((e)=>{const es=e.dataset.status||'';"
        "const ok=(st==='all')||(st==='measured'&&(es==='measured'||es==='published'))||(st==='assumed'&&(es==='assumed'||es==='contested'))||(es===st);"
        "e.classList.toggle('belief-dim',!ok);if(ok){act.add(e.dataset.sub);act.add(e.dataset.obj);}});"
        "nodes.forEach((n)=>{n.classList.toggle('belief-dim',st!=='all'&&!act.has(n.dataset.nid));n.classList.remove('belief-sel');});"
        "if(ins&&st==='all')ins.innerHTML=defIns;});});}"
        "nodes.forEach((n)=>{n.addEventListener('click',()=>{"
        "const nid=n.dataset.nid||'';"
        "nodes.forEach((x)=>{x.classList.toggle('belief-sel',x===n);x.classList.remove('belief-dim');});"
        "const inc=edges.filter((e)=>e.dataset.sub===nid||e.dataset.obj===nid);"
        "const nbr=new Set([nid]);inc.forEach((e)=>{nbr.add(e.dataset.sub);nbr.add(e.dataset.obj);});"
        "edges.forEach((e)=>e.classList.toggle('belief-dim',e.dataset.sub!==nid&&e.dataset.obj!==nid));"
        "nodes.forEach((x)=>x.classList.toggle('belief-dim',inc.length>0&&!nbr.has(x.dataset.nid)));"
        "if(ins){let h='<div><strong>'+escH(nid)+'</strong> <span class=\"sub\">('+escH(n.dataset.kind)+', '+escH(n.dataset.status)+')</span>: '+escH(n.dataset.label)+'</div>';"
        "if(inc.length){h+='<ul style=\"margin:6px 0 0 18px;padding:0\">';"
        "inc.forEach((e)=>{const lnk=e.dataset.anchor?' <a href=\"#'+escH(e.dataset.anchor)+'\">[jump to '+escH(e.dataset.ref)+']</a>':(e.dataset.ref?' ('+escH(e.dataset.ref)+')':'');"
        "h+='<li><span class=\"badge '+badgeCls(e.dataset.status)+'\">'+escH(e.dataset.status)+'</span> <code>'+escH(e.dataset.sub)+' --'+escH(e.dataset.pred)+'--&gt; '+escH(e.dataset.obj)+'</code>'+lnk+(e.dataset.ev||e.dataset.note?' &middot; '+escH(e.dataset.note||e.dataset.ev):'')+'</li>';});"
        "h+='</ul>';}ins.innerHTML=h;}});});"
        "edges.forEach((e)=>{e.addEventListener('click',()=>{"
        "edges.forEach((x)=>x.classList.toggle('belief-dim',x!==e));"
        "nodes.forEach((n)=>{n.classList.remove('belief-sel');n.classList.toggle('belief-dim',n.dataset.nid!==e.dataset.sub&&n.dataset.nid!==e.dataset.obj);});"
        "if(ins){const lnk=e.dataset.anchor?' &middot; <a href=\"#'+escH(e.dataset.anchor)+'\">Jump to adjudicated claim '+escH(e.dataset.ref)+'</a>':(e.dataset.ref?' &middot; Tested by <code>'+escH(e.dataset.ref)+'</code>':'');"
        "ins.innerHTML='<div><span class=\"badge '+badgeCls(e.dataset.status)+'\">'+escH(e.dataset.status)+'</span> <code>'+escH(e.dataset.sub)+' --'+escH(e.dataset.pred)+'--&gt; '+escH(e.dataset.obj)+'</code>'+lnk+'</div>'"
        "+(e.dataset.ev?'<div style=\"margin-top:4px\">'+escH(e.dataset.ev)+'</div>':'')"
        "+(e.dataset.note?'<div class=\"sub\" style=\"margin-top:2px\">'+escH(e.dataset.note)+'</div>':'');}});});})();"
        "(function(){function sweep6h(){const nowS=Math.floor(Date.now()/1000);"
        "document.querySelectorAll('[data-expires]').forEach((el)=>{const ex=+(el.getAttribute('data-expires')||0);"
        "if(ex>0&&nowS>=ex)el.style.display='none';});"
        "const lst=document.getElementById('latest-6h-list'),cnt=document.getElementById('latest-6h-count');"
        "if(lst&&cnt){const rem=Array.from(lst.querySelectorAll('li')).filter((x)=>x.style.display!=='none').length;"
        "cnt.textContent=rem+' active item(s) \\u00b7 auto-expire after 6h';}}"
        "sweep6h();setInterval(sweep6h,15000);})();"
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

    stage_section = _render_stage_progress_section(stage_doc)
    sim_results_section = _render_sim_results_section(
        root, stage_doc, inline_figures=inline_figures, active_exp=active_exp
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
        + (
            f"<span><a href='#sec-belief'>BELIEF GRAPH: {len(belief.get('nodes') or [])}N / {len(belief.get('claims') or [])}E</a></span>"
            if belief is not None
            else ""
        )
        + f"<span>RELATE: {html.escape(str(claims.get('relate_sha256', '-')))}</span>"
        f"<span>CONTEXT: {html.escape(str(claims.get('context_sha256', '-')))}</span>"
        "</div>"
        + stage_section
        + sim_results_section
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
            if rels
            else ""
        )
        + belief_section
        + (
            "<h2>Claims: Data Figure &amp; Confidence Interval Verdict</h2>"
            + "".join(cards)
            if rels
            else ""
        )
        + proposals_section
        + graph_section
        + llm_panel
        + "</div></body></html>\n"
    )


def build(
    root: Path | str,
    output: Path | str | None = None,
    *,
    stages_path: Path | str | None = None,
) -> Path:
    """Atomically write the self-contained HTML dashboard and return its path."""
    root = Path(root).resolve()
    out = Path(output) if output is not None else root / "results" / "dashboard.html"
    return atomic_write_text(
        out,
        render(root, inline_figures=True, stages_path=stages_path),
        encoding="utf-8",
    )


def discover_experiments(roots: Sequence[Path | str]) -> list[Path]:
    """Expand one or more experiment or parent directories into sorted adjudicated directories."""
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in roots:
        base = Path(raw).resolve()
        if (base / "results" / "claims.json").is_file():
            if base not in seen:
                seen.add(base)
                found.append(base)
            continue
        if base.is_dir():
            for claims_file in sorted(base.rglob("results/claims.json")):
                if ".snakemake" in claims_file.parts:
                    continue
                exp_dir = claims_file.parent.parent.resolve()
                if exp_dir not in seen:
                    seen.add(exp_dir)
                    found.append(exp_dir)
    return found


def build_multi(
    roots: Sequence[Path | str],
    out_dir: Path | str,
    *,
    title: str = "Claimcheck Campaign Dashboard",
) -> Path:
    """Build per-experiment dashboards plus a phosphor-terminal multi-experiment index.html."""
    exps = discover_experiments(roots)
    if not exps:
        raise FileNotFoundError(
            "No adjudicated experiment directories containing results/claims.json were found."
        )
    site_dir = Path(out_dir).resolve()
    site_dir.mkdir(parents=True, exist_ok=True)

    used_slugs: set[str] = set()
    exp_rows: list[str] = []
    claim_rows: list[str] = []
    tot_claims = tot_ok = tot_bad = tot_unv = tot_graph = tot_questions = 0

    for exp_dir in exps:
        base_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", exp_dir.name).strip("_") or "experiment"
        slug = base_slug
        suffix = 2
        while slug in used_slugs:
            slug = f"{base_slug}_{suffix}"
            suffix += 1
        used_slugs.add(slug)

        page_name = f"{slug}.html"
        build(exp_dir, site_dir / page_name)

        claims_doc = json.loads((exp_dir / "results" / "claims.json").read_text(encoding="utf-8"))
        ctx_title = ""
        ctx_file = exp_dir / "context.toml"
        if ctx_file.is_file():
            try:
                ctx_doc = tomllib.loads(ctx_file.read_text(encoding="utf-8"))
                ctx_title = str((ctx_doc.get("project") or {}).get("title") or "")
            except (OSError, tomllib.TOMLDecodeError):
                ctx_title = ""

        rels = claims_doc.get("relationships") or []
        n_ok = sum(1 for r in rels if r.get("verdict") == "agrees")
        n_bad = sum(1 for r in rels if r.get("verdict") == "refuted")
        n_unv = sum(1 for r in rels if r.get("verdict") == "unverifiable")
        has_graph = (exp_dir / "results" / "graph.ttl").is_file()
        n_open = 0
        prop_file = exp_dir / "results" / "proposals.json"
        if prop_file.is_file():
            try:
                pdoc = json.loads(prop_file.read_text(encoding="utf-8"))
                n_open = int(pdoc.get("n_unanswered", pdoc.get("n_questions", 0)) or 0)
            except (OSError, json.JSONDecodeError, ValueError):
                n_open = 0

        tot_claims += len(rels)
        tot_ok += n_ok
        tot_bad += n_bad
        tot_unv += n_unv
        tot_graph += int(has_graph)
        tot_questions += n_open

        proj_name = str(claims_doc.get("project") or exp_dir.name)
        graph_badge = (
            "<span class='badge v-agrees'>IN CORPUS</span>"
            if has_graph
            else "<span class='badge v-unverifiable'>NO GRAPH</span>"
        )
        exp_rows.append(
            "<tr>"
            f"<td><a href='{html.escape(page_name)}' style='color:var(--accent);font-weight:700'>"
            f"{html.escape(proj_name)}</a>"
            + (f"<div class='sub'>{html.escape(ctx_title)}</div>" if ctx_title else "")
            + f"<div class='sub'><code>{html.escape(str(exp_dir))}</code></div></td>"
            f"<td>{len(rels)}</td>"
            f"<td><span class='badge v-agrees'>{n_ok} HOLDS</span></td>"
            f"<td><span class='badge {'v-refuted' if n_bad else 'v-ctl'}'>{n_bad} REFUTED</span></td>"
            f"<td><span class='badge {'v-unverifiable' if n_unv else 'v-ctl'}'>{n_unv} UNVERIFIABLE</span></td>"
            f"<td>{graph_badge}</td>"
            f"<td>{n_open}</td>"
            "</tr>"
        )

        for r in rels:
            cid = str(r.get("id") or f"{r.get('x', '?')} ~ {r.get('y', '?')}")
            verd = str(r.get("verdict") or "unverifiable")
            is_ctl = bool(_CONTROL_RE.search(cid))
            bcls = "v-ctl" if is_ctl else (
                "v-agrees" if verd == "agrees" else (
                    "v-refuted" if verd == "refuted" else "v-unverifiable"
                )
            )
            est = r.get("estimate")
            est_s = f"{est:.4g}" if isinstance(est, int | float) and math.isfinite(est) else "null"
            lo, hi = r.get("ci_lo"), r.get("ci_hi")
            ci_s = (
                f"[{lo:.4g}, {hi:.4g}]"
                if isinstance(lo, int | float) and isinstance(hi, int | float)
                and math.isfinite(lo) and math.isfinite(hi)
                else "no CI"
            )
            anc = f"claim-{re.sub(r'[^A-Za-z0-9_-]+', '-', cid)}"
            claim_rows.append(
                "<tr>"
                f"<td><a href='{html.escape(page_name)}' style='color:var(--mut)'>"
                f"{html.escape(proj_name)}</a></td>"
                f"<td><a href='{html.escape(page_name)}#{html.escape(anc)}' "
                f"style='color:var(--accent)'><code>{html.escape(cid)}</code></a></td>"
                f"<td><code>{html.escape(str(r.get('method') or ''))}</code></td>"
                f"<td>{html.escape(est_s)} {html.escape(ci_s)}</td>"
                f"<td><span class='badge {bcls}'>{html.escape(verd.upper())}</span></td>"
                "</tr>"
            )

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    index_html = (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{html.escape(title)}</title><style>{_CSS}"
        "table{width:100%;border-collapse:collapse;font-size:13px}"
        "th,td{border:1px solid var(--line);padding:8px 10px;text-align:left;vertical-align:top}"
        "th{background:var(--panel);color:var(--mut);text-transform:uppercase;font-size:11.5px;letter-spacing:.07em}"
        "</style></head><body><div class='wrap'>"
        f"<h1>{html.escape(title)}</h1>"
        f"<div class='sub'>Multi-experiment Claimcheck ledger built {html.escape(stamp)}</div>"
        "<div class='meta'>"
        f"<span>EXPERIMENTS: {len(exps)}</span>"
        f"<span>CLAIMS: {tot_claims}</span>"
        f"<span style='color:var(--ok)'>HOLDS: {tot_ok}</span>"
        f"<span style='color:var(--bad)'>REFUTED: {tot_bad}</span>"
        f"<span style='color:var(--unv)'>UNVERIFIABLE: {tot_unv}</span>"
        f"<span>IN CORPUS: {tot_graph}/{len(exps)}</span>"
        f"<span>OPEN QUESTIONS: {tot_questions}</span>"
        "</div>"
        "<h2>Experiments</h2>"
        "<section class='card'><table><thead><tr>"
        "<th>Experiment</th><th>Claims</th><th>Holds</th><th>Refuted</th>"
        "<th>Unverifiable</th><th>Ontology Graph</th><th>Open Questions</th>"
        f"</tr></thead><tbody>{''.join(exp_rows)}</tbody></table></section>"
        "<h2>All Adjudicated Claims</h2>"
        "<section class='card'><table><thead><tr>"
        "<th>Experiment</th><th>Claim ID</th><th>Estimator</th>"
        "<th>Estimate [95% CI]</th><th>Verdict</th>"
        f"</tr></thead><tbody>{''.join(claim_rows)}</tbody></table></section>"
        "</div></body></html>\n"
    )
    return atomic_write_text(site_dir / "index.html", index_html, encoding="utf-8")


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
                if route.startswith("/figures/sim/"):
                    m_idx = re.fullmatch(r"(\d+)\.png", route[len("/figures/sim/"):])
                    if not m_idx:
                        self._send_bytes(404, b"Not found\n", "text/plain; charset=utf-8")
                        return
                    sim_items = _discover_sim_figures(target_root, load_stage_progress(target_root))
                    idx_n = int(m_idx.group(1))
                    if idx_n < 0 or idx_n >= len(sim_items):
                        self._send_bytes(404, b"Not found\n", "text/plain; charset=utf-8")
                        return
                    sim_png: Path = sim_items[idx_n]["png_path"]
                    self._serve_claim_figure(sim_png.name, sim_png.parent)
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
        prog="claimcheck-dashboard",
        description="Build or serve self-contained HTML dashboards (single experiment or --multi campaign index).",
    )
    ap.add_argument("root", type=Path, nargs="?", help="experiment directory containing results/claims.json")
    ap.add_argument("output", type=Path, nargs="?", help="output HTML path (default: <root>/results/dashboard.html)")
    ap.add_argument(
        "--multi",
        type=Path,
        nargs="+",
        default=None,
        help="build a multi-experiment campaign dashboard index from experiment or parent directories",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output directory for --multi (default: ./campaign_dashboard)",
    )
    ap.add_argument(
        "--title",
        default="Claimcheck Campaign Dashboard",
        help="campaign title for --multi index.html",
    )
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
    ap.add_argument(
        "--stages",
        type=Path,
        default=None,
        help="optional stages.toml or campaign_status.json path for top stage progress bar",
    )
    a = ap.parse_args(argv)
    if a.multi:
        out_dir = a.out if a.out is not None else (a.output if a.output is not None else Path("campaign_dashboard"))
        idx = build_multi(a.multi, out_dir, title=a.title)
        print(f"campaign dashboard -> {idx}")
        if a.do_open:
            opened = open_dashboard(idx)
            if not opened:
                print(f"open in browser: {idx.resolve().as_uri()}")
        return 0
    if a.root is None:
        ap.error("provide an experiment directory <root> or pass --multi <dir1> [<dir2> ...]")
    out = build(a.root, a.output, stages_path=a.stages)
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
