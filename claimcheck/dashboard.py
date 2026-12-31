"""Show a project as one web page: every claim with its figure, its interval and its verdict.

The page is made from `context.toml` and the files that the other commands wrote, above all `results/claims.json`. No
verdict is decided here. Every claim has a card with two halves. On the left is its figure. On the right is a drawing
of what was claimed and of the 95% interval, which is the range of values that the data allow, so a look tells whether
the two meet. The page also shows what rests on what (the belief graph, see `claimcheck.belief`) and which questions
are still open.

It needs nothing but the standard library. A page that is written to a file has its pictures inside, so one file is all
you need to send. With `--serve` a small web server on this computer makes the page anew at every visit, and its
buttons can run the workflow and ask a language model.

    python -m claimcheck.dashboard <project-dir> [page.html] [--open]
    python -m claimcheck.dashboard <project-dir> --serve [--port 8765] [--open]
    python -m claimcheck.dashboard --multi <project-dir> <project-dir> --out <folder>
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import csv
import functools
import glob
import gzip
import hashlib
import heapq
import html
import http.server
import json
import math
import os
import platform
import re
import secrets
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
import tomllib
import urllib.parse
import webbrowser
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from claimcheck._io import atomic_write_text, command, read_json
from claimcheck.exceptions import ProjectError
from claimcheck.figures import result_line
from claimcheck.relate import no_verdicts
from claimcheck.workflow import checkout

__all__ = [
    "MAX_BODY_SECONDS",
    "MAX_POST_BYTES",
    "TOKEN_HEADER",
    "build",
    "build_multi",
    "create_server",
    "discover_experiments",
    "discover_tutorials",
    "host_name",
    "launch_browser",
    "load_stage_progress",
    "open_dashboard",
    "render",
    "serve_dashboard",
]

#: The words that mark a claim as a control if they are in its id, as in `A1_CONTROL_shuffled`. The answer to a control
#: is known beforehand: it tests the method. So it gets a muted colour and not the green or red of a result.
_CONTROL_RE = re.compile(r"(?:^|_)(?:CONTROL|KNOWN_ANSWER|BASELINE|DEGENERATE)(?:$|_)", re.I)

#: Pictures as text (base64), ready to go into a page. The key is the path, the time of the last change and the size.
#: So a picture that was drawn again is also read again.
_PNG_B64_CACHE: dict[tuple[str, int, int], str] = {}
#: The live server answers several requests at the same time, and only one of them may touch the cache at once.
_PNG_B64_CACHE_LOCK = threading.Lock()
#: How many pictures are kept. After that, each new one pushes out the one that was read first.
_PNG_B64_CACHE_MAX = 256

#: The style sheet of the page: light green letters on black, and square corners. `--ok`, `--bad` and `--unv` are the
#: colours of `agrees`, `refuted` and `unverifiable`, and `--ctl` is the one of the controls. A backslash at the end of
#: a line only breaks a rule that is too long for one line here. It is not in the page.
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
.ci-warn{border:1px dashed var(--warn);background:#1b1404;color:#ffe29a;padding:6px 10px;
font-size:12.5px;overflow-wrap:anywhere}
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
input,select,textarea,button{font:inherit;background:#030704;color:var(--fg);\
border:1px solid var(--line);padding:6px 8px;width:100%}
button{cursor:pointer;width:auto;padding:6px 14px;border-color:var(--accent);color:var(--accent);
font-weight:700;text-transform:uppercase;letter-spacing:.08em}
button:hover{background:#0b2413}
label{display:block;font-size:11.5px;color:var(--mut);text-transform:uppercase;letter-spacing:.08em;margin-bottom:3px}
.stage-hero{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:12px;margin-bottom:8px}
.stage-pct-big{font-family:"VT323","Share Tech Mono",ui-monospace,monospace;\
font-size:36px;line-height:1;color:var(--accent);text-shadow:var(--glow)}
.stage-bar-outer{display:block;width:100%;height:14px;\
border:1px solid var(--accent);background:#030804;margin:6px 0 12px}
.stage-bar-inner{display:block;height:100%;background:var(--accent)}
.stage-rail{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:8px;margin:10px 0 14px}
.stage-step{background:var(--panel);border:1px solid var(--line);padding:8px 10px;\
display:flex;flex-direction:column;gap:4px}
.stage-step-running{border-color:var(--accent)}
.stage-step-head{display:flex;justify-content:space-between;align-items:center;gap:6px;\
font-size:11.5px;font-weight:700}
.st-tag{display:inline-block;padding:1px 6px;font-size:10.5px;font-weight:700;letter-spacing:.08em;\
text-transform:uppercase;border:1px solid var(--accent);color:var(--accent);white-space:nowrap}
.st-running{background:var(--accent);color:#050a06}
.st-queued{border-style:dashed;color:var(--fg)}
.st-not-started{border-color:var(--mut);color:var(--mut)}
.st-stopped,.st-stale{border-color:var(--warn);color:var(--warn)}
.pbar{display:block;height:8px;border:1px solid var(--mut);background:#030804;min-width:90px;margin-top:4px}
.pbar>i{display:block;height:100%;background:var(--accent)}
.sim-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:14px;margin:10px 0 18px}
.sim-card{background:var(--panel);border:1px solid var(--line);padding:10px 12px;\
display:flex;flex-direction:column;gap:8px}
.belief-svg-wrap{background:#030804;border:1px solid var(--line);padding:8px 10px;margin:8px 0 10px;overflow-x:auto}
.belief-svg{display:block;width:100%;height:auto;min-width:720px}
.belief-filter{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0 8px}
.belief-tab{padding:3px 9px;font-size:11.5px;border:1px solid var(--line);background:var(--panel);color:var(--mut);\
cursor:pointer;text-transform:uppercase;letter-spacing:.07em;font-weight:700;width:auto}
.belief-tab[aria-selected="true"],.belief-tab:hover{border-color:var(--accent);color:var(--accent);background:#091d0f}
.belief-node,.belief-edge{cursor:pointer;transition:opacity .12s linear}
.belief-dim{opacity:.15}
.belief-sel rect{stroke-width:2.6!important}
.belief-inspector{background:var(--panel);border:1px solid var(--line);border-left:3px solid var(--accent);\
padding:8px 12px;margin:0 0 12px;font-size:12.5px}
""".strip()


def _is_control(row: dict[str, Any]) -> bool:
    """Whether a claim is a control: its id has a word of `_CONTROL_RE`, or its source begins like `control:`."""
    cid = str(row.get("id", ""))
    src = str((row.get("evidence") or {}).get("source", ""))
    return bool(_CONTROL_RE.search(cid)) or src.lower().startswith(("control:", "known answer:", "random control:"))


def _has_pool_criteria(row: dict[str, Any]) -> bool:
    """Whether a claim comes with the criteria of a pool check, which `_render_pool_check_svg` explains.

    A `pool_check` goes by them alone and has no interval. A `pooled_sd` or `pooled_se` has them beside its interval.
    """
    return row.get("method") == "pool_check" or bool(row.get("pool_criteria"))


def _finite_float(val: Any) -> float | None:
    """The value as a number, or None if it is not a finite one. A number in quotes counts, True and False do not."""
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


def _has_interval(row: dict[str, Any]) -> bool:
    """Whether a claim has an interval with two finite ends."""
    return _finite_float(row.get("ci_lo")) is not None and _finite_float(row.get("ci_hi")) is not None


def _parse_range_bounds(rng: Any) -> tuple[float | None, float | None, bool, bool]:
    """The two ends of a claimed range as numbers, and then whether each of them is open.

    An end is open if it is infinite, empty or not a number, and then its number is None. Something that is not a pair
    has no ends at all, neither numbers nor open ones.
    """
    if not isinstance(rng, (list, tuple)) or len(rng) != 2:
        return None, None, False, False
    # What is not a plain number is read by its text. So a number from another package, such as numpy, counts too.
    lo, hi = (_finite_float(end if isinstance(end, (int, float)) else str(end)) for end in rng)
    return lo, hi, lo is None, hi is None


def _fmt_num(val: Any) -> str:
    """A number or a range the way the page shows it, and `-` if there is nothing. A whole number stays as it is."""
    if val is None:
        return "-"
    # A range, with up to six significant digits for each end. An end without a limit reads `open`, `-inf` or `+inf`.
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
        # Three decimals. A very small number would then read 0.000, so it gets four significant digits instead.
        return f"{val:.4g}" if abs(val) < 1e-3 and val != 0 else f"{val:.3f}"
    return str(val)


def _fmt_tick(val: float) -> str:
    """The label of a tick on an axis. It is short, because there is little room."""
    # The position of a tick is computed, and where it should be zero, a tiny rest can be left over.
    if abs(val) < 1e-12:
        return "0"
    # Three significant digits are enough for a large or a small number.
    if abs(val) >= 1000 or (0 < abs(val) < 1e-2):
        return f"{val:.3g}"
    # Any other gets three decimals, without zeros at the end.
    return f"{val:.3f}".rstrip("0").rstrip(".")


def _badge_class(row: dict[str, Any]) -> str:
    """The style class that colours the badge of a claim: the colour of its verdict, or the muted one of a control."""
    if _is_control(row):
        return "v-ctl"
    v = row.get("verdict", "")
    if v == "agrees":
        return "v-agrees"
    if v == "refuted":
        return "v-refuted"
    return "v-unverifiable"


def _badge_label(row: dict[str, Any]) -> str:
    """The words on the badge of a claim: its verdict in capitals, and CONTROL before it if it is one."""
    verdict = str(row.get("verdict", "unverifiable")).upper()
    if _is_control(row):
        return f"CONTROL \u00b7 {verdict}"
    return verdict


def _status_dot_html(row: dict[str, Any]) -> str:
    """The mark before a claim: a full dot if it agrees or is refuted, a half one if not, a diamond for a control."""
    if _is_control(row):
        return "<span class='status-dot dot-ctl' title='Control / known-answer claim'>&#9670;</span>"
    v = str(row.get("verdict", "unverifiable"))
    if v == "agrees":
        return "<span class='status-dot dot-agrees' title='Agrees with prediction'>&#9679;</span>"
    if v == "refuted":
        return "<span class='status-dot dot-refuted' title='Refuted by 95% CI'>&#9679;</span>"
    return "<span class='status-dot dot-unverifiable' title='Unverifiable / inconclusive'>&#9680;</span>"


def _claim_statement(row: dict[str, Any]) -> str:
    """What a claim says: the `source` of its evidence on one line, or else its two columns, or else its method."""
    src = " ".join(str((row.get("evidence") or {}).get("source", "")).split())
    if src:
        return src
    x = str(row.get("x") or "").strip()
    y = str(row.get("y") or "").strip()
    if x and y and x != y:
        return f"{x} ~ {y}"
    return y or x or str(row.get("method") or "")


def _visual_palette(row: dict[str, Any]) -> tuple[str, str, str, str]:
    """How to colour the drawing of a claim: the dot, the filling of the box, the classes of the dot and the ruling."""
    if _is_control(row):
        return "#9ad0b2", "rgba(123,147,135,0.22)", "ci-dot-ctl", "ci-ruling-ctl"
    v = str(row.get("verdict", "unverifiable"))
    if v == "agrees":
        return "#2be86b", "rgba(43,232,107,0.18)", "ci-dot-agrees", "ci-ruling-agrees"
    if v == "refuted":
        return "#ff4d4d", "rgba(255,77,77,0.18)", "ci-dot-refuted", "ci-ruling-refuted"
    return "#fab219", "rgba(250,178,25,0.18)", "ci-dot-unverifiable", "ci-ruling-unverifiable"


def _plain_ruling(row: dict[str, Any]) -> str:
    """The ruling below the drawing: one line in plain words that says why the claim got its verdict."""
    verdict = str(row.get("verdict", "unverifiable"))
    why = str(row.get("why") or "")
    unit = row.get("resampling_unit")
    more_units = "collect more independent units" + (f" ({unit})" if unit else "")
    is_ctl = _is_control(row)
    prefix = "Control check: " if is_ctl else ""

    # Something in `context.toml` is wrong, such as a column that does not exist, so the claim could not be judged.
    if row.get("spec_error"):
        return f"{prefix}Mistake in context.toml -> run python -m claimcheck.validate to see what to correct"

    # A pool check asks whether several groups scatter alike. It goes by criteria and has no interval.
    if row.get("method") == "pool_check":
        if verdict == "agrees":
            return f"{prefix}Equal-variance & protocol criteria pass -> pooling across groups is justified"
        if verdict == "refuted":
            return f"{prefix}Group variances or protocols differ -> do not pool; stratify by condition"
        return f"{prefix}No criterion failed, but too few groups/replicates to confirm equal variance"

    # Without an interval there is no verdict, and `relate` wrote down the reason.
    if not _has_interval(row):
        return f"{prefix}No 95% CI could be computed -> {why or 'no reason was recorded'}"

    # Now there is one. If a range was claimed, the whole interval has to lie in it. If a single value was claimed, it
    # has to lie in the interval, and the interval must not be too wide to tell.
    has_range = row.get("claimed_range") is not None
    if verdict == "agrees":
        if has_range:
            return f"{prefix}Entire 95% CI sits inside predicted zone -> supported"
        # Not "supported": an interval that holds the predicted value holds other values too.
        return f"{prefix}Prediction sits inside 95% CI -> not contradicted"
    if verdict == "refuted":
        if has_range:
            return f"{prefix}95% CI falls outside predicted zone -> refuted"
        return f"{prefix}Entire 95% CI misses prediction -> refuted"
    # No verdict. The reason that `relate` wrote down says whether the interval was too wide.
    if "wide" in why.lower() or "discriminating" in why.lower():
        return f"{prefix}95% CI is too wide to discriminate -> {more_units}"
    return f"{prefix}95% CI straddles boundary / too wide -> {more_units}"


def _compute_domain(
    row: dict[str, Any],
) -> tuple[float, float, float | None, float | None, bool, bool] | None:
    """The two ends of the axis for a drawing, followed by the claimed range as `_parse_range_bounds` gives it.

    None if the claim has no interval, because then there is nothing to draw on an axis.
    """
    ci_lo = _finite_float(row.get("ci_lo"))
    ci_hi = _finite_float(row.get("ci_hi"))
    est = _finite_float(row.get("estimate"))
    if ci_lo is None or ci_hi is None:
        return None
    rng = row.get("claimed_range")
    r_lo, r_hi, lo_open, hi_open = _parse_range_bounds(rng)
    claimed = _finite_float(row.get("claimed")) if rng is None else None

    # Everything that is drawn has to be on the axis: the interval, the estimate, and what was claimed.
    pts = [p for p in (ci_lo, ci_hi, est, claimed, r_lo, r_hi) if p is not None]
    raw_min = min(pts)
    raw_max = max(pts)
    span = raw_max - raw_min
    # Leave 18% free on both sides, so that nothing touches the edge. If all the numbers are the same there is no width
    # to take 18% of. Then it is 18% of the number itself, and at least 0.1.
    pad = max(abs(raw_min) * 0.18, 0.1) if span < 1e-12 else span * 0.18
    return raw_min - pad, raw_max + pad, r_lo, r_hi, lo_open, hi_open


def _render_pool_check_svg(row: dict[str, Any]) -> str:
    """The drawing for a `pool_check`: a box for each of its three criteria, and a bar with the verdict below them.

    A `pooled_sd` or `pooled_se` without an interval gets the boxes too, and the bar says that the interval is missing.

    A pool check asks whether several groups scatter alike, so that one standard deviation may stand for all of them.
    `docs/pooled_sd.md` explains the criteria and their limits.
    """
    crit = row.get("pool_criteria") or {}
    verdict = str(row.get("verdict", "unverifiable"))
    dot_col, _, dot_cls, _ = _visual_palette(row)

    # F-max divides the largest variance of a group, which is its standard deviation squared, by the smallest one.
    # Brown-Forsythe tests whether the groups scatter alike. The third criterion asks whether all rows were made in the
    # same way, such as with one time step.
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
        # Green is a pass, red a failure, and grey was not computed. Amber is a pass that confirms nothing, because
        # some of the groups are too small for the test.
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

        # The number and its limit. The box is narrow, so if there is only a reason, it is cut after 24 letters.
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

    # The verdict on all of it goes into the bar below the boxes.
    overall_map = {
        "agrees": "OVERALL POOL CHECK: PASS (EQUAL VARIANCES CONFIRMED)",
        "refuted": "OVERALL POOL CHECK: FAIL (DO NOT POOL ACROSS GROUPS)",
        "unverifiable": "OVERALL POOL CHECK: UNCONFIRMED (INSUFFICIENT DF / GROUPS)",
    }
    overall_txt = overall_map.get(verdict, f"OVERALL POOL CHECK: {verdict.upper()}")
    if row.get("method") != "pool_check":
        overall_txt = "NO 95% CONFIDENCE INTERVAL COMPUTED"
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
    """The drawing for a claim that has no interval: a dashed box that says why."""
    dot_col, _, dot_cls, _ = _visual_palette(row)
    title = "SPECIFICATION ERROR — NOT EVALUATED" if row.get("spec_error") else "NO 95% CONFIDENCE INTERVAL COMPUTED"
    why = " ".join(str(row.get("why") or "Insufficient independent units or missing values.").split())
    # The box has room for two lines of 68 letters. The full reason is in the details at the end of the card.
    line1 = why[:68] + ("..." if len(why) > 68 else "")
    line2 = why[68:136] + ("..." if len(why) > 136 else "") if len(why) > 68 else ""
    est = _finite_float(row.get("estimate"))
    est_note = (
        f"Point estimate: {_fmt_num(est)} (interval unavailable)" if est is not None else "Point estimate: unavailable"
    )
    return (
        "<svg class='ci-svg ci-diag-svg' viewBox='0 0 520 156' role='img' "
        "aria-label='Diagnostic box: no confidence interval computed'>"
        f"<rect x='14' y='14' width='492' height='128' fill='#061109' stroke='{dot_col}' "
        "stroke-dasharray='5,4' stroke-width='1.3'/>"
        f"<circle cx='38' cy='42' r='10' fill='{dot_col}' fill-opacity='0.2'/>"
        f"<circle cx='38' cy='42' r='5.5' fill='{dot_col}' class='ci-dot {dot_cls}'/>"
        f"<text x='56' y='46' fill='{dot_col}' font-size='12' font-weight='700'>{html.escape(title)}</text>"
        f"<text x='28' y='76' fill='#d8ffe4' font-size='11'>{html.escape(line1)}</text>"
        + (f"<text x='28' y='94' fill='#d8ffe4' font-size='11'>{html.escape(line2)}</text>" if line2 else "")
        + f"<text x='28' y='124' fill='#84b895' font-size='10.5'>{html.escape(est_note)}</text>"
        "</svg>"
    )


#: Where the axis begins and ends in the drawing on a card, which is 520 wide and 156 high.
_AXIS_X0, _AXIS_X1 = 32.0, 488.0


def _x_on_axis(value: float, lo: float, hi: float, x0: float, x1: float) -> float:
    """Where a value sits on an axis that shows `lo` at x0 and `hi` at x1. It never leaves the axis."""
    return max(x0, min(x1, x0 + (value - lo) / (hi - lo) * (x1 - x0)))


def _zone_on_axis(
    lo: float | None, hi: float | None, place: Callable[[float], float], x0: float, x1: float
) -> tuple[float, float]:
    """Where a claimed range begins and ends on an axis from x0 to x1. An open end goes on to the end of the axis.

    `place` turns a value into its position on that axis.
    """
    left = x0 if lo is None else place(lo)
    right = x1 if hi is None else place(hi)
    return min(left, right), max(left, right)


def _interval_and_estimate(row: dict[str, Any]) -> tuple[float, float, float]:
    """The two ends of the interval, and the estimate. If that is missing, the middle of the interval stands for it."""
    ci_lo, ci_hi = float(row["ci_lo"]), float(row["ci_hi"])
    est = _finite_float(row.get("estimate"))
    return ci_lo, ci_hi, est if est is not None else 0.5 * (ci_lo + ci_hi)


def _interval_box(x_lo: float, x_hi: float, x_est: float, least: float) -> tuple[float, float]:
    """Where the box of the interval begins, and its width. It is at least `least` wide, or nobody would see it."""
    width = abs(x_hi - x_lo)
    return (min(x_lo, x_hi), width) if width >= least else (x_est - least / 2.0, least)


def _label_svg(x: float, y: float, text: str, border: str, colour: str) -> str:
    """A label in a small box. It is centred at x, but it always stays inside the drawing on the card."""
    # A letter is about 6.3 wide, and there is some room on both sides of the text.
    width = max(92.0, min(484.0, len(text) * 6.3 + 16.0))
    middle = max(14.0 + width / 2.0, min(506.0 - width / 2.0, x))
    return (
        f"<rect x='{middle - width / 2.0:.1f}' y='{y:.1f}' width='{width:.1f}' height='19' fill='#040c06' "
        f"stroke='{border}' stroke-width='1'/>"
        f"<text x='{middle:.1f}' y='{y + 13.3:.1f}' text-anchor='middle' fill='{colour}' "
        f"font-size='10.5' font-weight='700'>{html.escape(text)}</text>"
    )


def _claimed_svg(row: dict[str, Any], place: Callable[[float], float]) -> str:
    """What was claimed, for the drawing on a card: a zone if it is a range, or else one dashed line.

    It is empty if the claim has neither a range nor a number. `place` turns a value into its position on the axis.
    """
    rng = row.get("claimed_range")
    if rng is None:
        claimed = _finite_float(row.get("claimed"))
        if claimed is None:
            return ""
        x = place(claimed)
        return (
            f"<line class='ci-target-line' x1='{x:.1f}' y1='25' x2='{x:.1f}' y2='96' "
            "stroke='#9ef5b5' stroke-width='1.7' stroke-dasharray='4,3'/>"
            f"<polygon points='{x:.1f},25 {x - 4.5:.1f},31 {x + 4.5:.1f},31' fill='#9ef5b5'/>"
        ) + _label_svg(x, 5.0, f"PREDICTED: {_fmt_num(claimed)}", "#2b7a44", "#9ef5b5")

    lo, hi, lo_open, hi_open = _parse_range_bounds(rng)
    left, right = _zone_on_axis(lo, hi, place, _AXIS_X0, _AXIS_X1)
    parts = [
        f"<rect class='ci-target-zone' x='{left:.1f}' y='30' width='{max(2.0, right - left):.1f}' height='66' "
        "fill='rgba(59,255,110,0.08)' stroke='none'/>"
    ]
    # Each end of the zone is a dashed line. An open one has an arrow instead.
    if lo is not None:
        parts.append(
            f"<line class='ci-target-line' x1='{left:.1f}' y1='26' x2='{left:.1f}' y2='96' "
            "stroke='#3bff6e' stroke-width='1.5' stroke-dasharray='4,3'/>"
        )
    elif lo_open:
        parts.append(
            f"<text class='ci-open-arrow' x='{_AXIS_X0 + 4:.1f}' y='44' fill='#3bff6e' "
            "font-size='10.5' font-weight='700'>&#9664; -inf</text>"
        )
    if hi is not None:
        parts.append(
            f"<line class='ci-target-line' x1='{right:.1f}' y1='26' x2='{right:.1f}' y2='96' "
            "stroke='#3bff6e' stroke-width='1.5' stroke-dasharray='4,3'/>"
        )
    elif hi_open:
        parts.append(
            f"<text class='ci-open-arrow' x='{_AXIS_X1 - 4:.1f}' y='44' text-anchor='end' "
            "fill='#3bff6e' font-size='10.5' font-weight='700'>+inf &#9654;</text>"
        )
    middle = 0.5 * (left + right)
    return "".join(parts) + _label_svg(middle, 5.0, f"PREDICTED ZONE: {_fmt_num(rng)}", "#2b7a44", "#9ef5b5")


def _measured_svg(row: dict[str, Any], place: Callable[[float], float]) -> str:
    """What was measured, for the drawing on a card: the interval as a box, and the estimate as a dot in it.

    `place` turns a value into its position on the axis.
    """
    colour, filling, dot_class, _ = _visual_palette(row)
    ci_lo, ci_hi, est = _interval_and_estimate(row)
    x_lo, x_hi, x_est = place(ci_lo), place(ci_hi), place(est)
    box_x, box_w = _interval_box(x_lo, x_hi, x_est, 3.0)
    # The line through the box has a bar at each end, and the dot is made of three circles.
    return (
        f"<rect class='ci-box' x='{box_x:.1f}' y='48' width='{box_w:.1f}' height='32' "
        f"fill='{filling}' stroke='{colour}' stroke-width='1.3'/>"
        f"<line class='ci-whisker' x1='{x_lo:.1f}' y1='64' x2='{x_hi:.1f}' y2='64' "
        f"stroke='{colour}' stroke-width='3'/>"
        f"<line x1='{x_lo:.1f}' y1='53' x2='{x_lo:.1f}' y2='75' stroke='{colour}' stroke-width='2.2'/>"
        f"<line x1='{x_hi:.1f}' y1='53' x2='{x_hi:.1f}' y2='75' stroke='{colour}' stroke-width='2.2'/>"
        f"<circle cx='{x_est:.1f}' cy='64' r='11.5' fill='{colour}' fill-opacity='0.22'/>"
        f"<circle cx='{x_est:.1f}' cy='64' r='7.5' fill='#050a06' stroke='{colour}' stroke-width='2'/>"
        f"<circle class='ci-dot {dot_class}' cx='{x_est:.1f}' cy='64' r='4.8' fill='{colour}'/>"
    ) + _label_svg(x_est, 98.0, f"MEASURED: {_fmt_num(est)}  [{_fmt_num(ci_lo)}, {_fmt_num(ci_hi)}]", colour, colour)


def _axis_svg(lo: float, hi: float) -> str:
    """The axis from `lo` to `hi` at the bottom of the drawing on a card, with five ticks."""
    parts = [f"<line x1='{_AXIS_X0:.1f}' y1='126' x2='{_AXIS_X1:.1f}' y2='126' stroke='#2c6b41' stroke-width='1.2'/>"]
    for k in range(5):
        share = k / 4.0
        x = _AXIS_X0 + share * (_AXIS_X1 - _AXIS_X0)
        # The first and the last label are turned inwards, so that they stay inside the drawing.
        anchor = "start" if k == 0 else ("end" if k == 4 else "middle")
        parts.append(
            f"<line x1='{x:.1f}' y1='126' x2='{x:.1f}' y2='132' stroke='#2c6b41' stroke-width='1.2'/>"
            f"<text x='{x:.1f}' y='146' text-anchor='{anchor}' fill='#84b895' font-size='10'>"
            f"{html.escape(_fmt_tick(lo + share * (hi - lo)))}</text>"
        )
    return "".join(parts)


def _render_ci_svg(row: dict[str, Any]) -> str:
    """The drawing on the card of a claim: what was claimed and what was measured, on the same axis.

    What was claimed is a dashed line, or a green zone if it is a range. What was measured is a dot in a box, and the
    box is as wide as the interval.
    """
    # Without an interval there is nothing to put on an axis. Then the criteria or the reason are shown instead.
    domain = _compute_domain(row) if _has_interval(row) else None
    if domain is None:
        if _has_pool_criteria(row):
            return _render_pool_check_svg(row)
        return _render_diagnostic_no_ci_svg(row)

    lo, hi = domain[:2]
    place = functools.partial(_x_on_axis, lo=lo, hi=hi, x0=_AXIS_X0, x1=_AXIS_X1)
    return (
        "<svg class='ci-svg' viewBox='0 0 520 156' role='img' "
        "aria-label='95% confidence interval and predicted target diagram'>"
        f"<line x1='{_AXIS_X0:.1f}' y1='64' x2='{_AXIS_X1:.1f}' y2='64' stroke='#12381e' stroke-width='1'/>"
        + _claimed_svg(row, place)
        + _measured_svg(row, place)
        + _axis_svg(lo, hi)
        + "</svg>"
    )


def _mini_no_interval_svg(row: dict[str, Any]) -> str:
    """The small drawing for a claim without an interval: a dot for each criterion of a pool check, or a short note."""
    dot_col, _, _, _ = _visual_palette(row)
    if _has_pool_criteria(row):
        crit = row.get("pool_criteria") or {}
        dots: list[str] = []
        for idx, key in enumerate(("fmax", "bf", "protocol")):
            c = (crit.get(key) or {}) if isinstance(crit, dict) else {}
            # The colours are those of `_render_pool_check_svg`.
            passed = "#fab219" if c.get("informative") is False else "#2be86b"
            col = {"pass": passed, "fail": "#ff4d4d"}.get(str(c.get("result")), "#8aa894")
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


def _render_mini_ci_svg(row: dict[str, Any]) -> str:
    """The drawing of `_render_ci_svg` for a row of the overview table: 180 wide, 28 high, and without labels."""
    colour, filling, dot_class, _ = _visual_palette(row)
    domain = _compute_domain(row) if _has_interval(row) else None
    if domain is None:
        return _mini_no_interval_svg(row)

    # The axis leaves 10 free on both sides.
    x0, x1 = 10.0, 170.0
    place = functools.partial(_x_on_axis, lo=domain[0], hi=domain[1], x0=x0, x1=x1)
    parts = [
        "<svg class='mini-ci-svg' viewBox='0 0 180 28' aria-hidden='true'>",
        "<rect x='2' y='2' width='176' height='24' fill='#040c06' stroke='#144926'/>",
        f"<line x1='{x0:.1f}' y1='14' x2='{x1:.1f}' y2='14' stroke='#12381e' stroke-width='1'/>",
    ]

    # What was claimed: a zone with a dashed line at each end that is not open, or one dashed line.
    rng = row.get("claimed_range")
    claimed = _finite_float(row.get("claimed")) if rng is None else None
    if rng is not None:
        lo, hi, _, _ = _parse_range_bounds(rng)
        left, right = _zone_on_axis(lo, hi, place, x0, x1)
        parts.append(
            f"<rect x='{left:.1f}' y='4' width='{max(2.0, right - left):.1f}' height='20' "
            "fill='rgba(59,255,110,0.10)'/>"
        )
        for end, x in ((lo, left), (hi, right)):
            if end is not None:
                parts.append(
                    f"<line x1='{x:.1f}' y1='3' x2='{x:.1f}' y2='25' stroke='#3bff6e' stroke-dasharray='2,2'/>"
                )
    elif claimed is not None:
        x = place(claimed)
        parts.append(
            f"<line x1='{x:.1f}' y1='3' x2='{x:.1f}' y2='25' stroke='#9ef5b5' stroke-width='1.3' "
            "stroke-dasharray='2,2'/>"
        )

    # What was measured: the interval as a box, and the dot of the estimate.
    ci_lo, ci_hi, est = _interval_and_estimate(row)
    x_lo, x_hi, x_est = place(ci_lo), place(ci_hi), place(est)
    box_x, box_w = _interval_box(x_lo, x_hi, x_est, 2.5)
    parts.append(
        f"<rect x='{box_x:.1f}' y='8' width='{box_w:.1f}' height='12' fill='{filling}' "
        f"stroke='{colour}' stroke-width='1'/>"
        f"<line x1='{x_lo:.1f}' y1='14' x2='{x_hi:.1f}' y2='14' stroke='{colour}' stroke-width='2'/>"
        f"<circle class='mini-dot {dot_class}' cx='{x_est:.1f}' cy='14' r='4' fill='{colour}'/>"
        "</svg>"
    )
    return "".join(parts)


def _fmt_method_and_p(row: dict[str, Any]) -> str:
    """The method of a claim, and its p-value: how often chance alone would show as much as the data do."""
    method = str(row.get("method") or "-")
    if method == "pool_check":
        return "pool_check \u00b7 deterministic"
    pv = row.get("p_value")
    if pv is None:
        return method
    # Most p-values count shuffles of the data. If none of them came as far as the real data, p is at the smallest
    # value that this number of shuffles can give, and the true one may be smaller.
    if row.get("p_at_floor") and row.get("p_floor") is not None:
        p_txt = f"p < {_fmt_num(row['p_floor'])}"
    else:
        p_txt = f"p = {_fmt_num(pv)}"
    # A test of a share says which share it compares with, such as 1/6 for a die.
    if row.get("p_null") is not None:
        p_txt += f" (vs {_fmt_num(row['p_null'])})"
    return f"{method} \u00b7 {p_txt}"


def _render_warning(warning: dict[str, Any]) -> str:
    """A warning about a claim as a dashed box: what kind it is, and why. It never changes the verdict."""
    code = str(warning.get("code") or "warning").replace("_", " ")
    return (
        f"<div class='ci-warn'><strong>WARNING: {html.escape(code)}</strong> "
        f"{html.escape(str(warning.get('why') or ''))}</div>"
    )


def _render_ci_box(row: dict[str, Any], warnings: Sequence[dict[str, Any]] = ()) -> str:
    """The right half of a claim's card: the drawing, the ruling, the warnings, the numbers, and details to unfold."""
    _, _, _, ruling_cls = _visual_palette(row)
    target = row["claimed_range"] if row.get("claimed_range") is not None else row.get("claimed")
    est = _fmt_num(row.get("estimate"))
    # What was measured, and for the corner of the panel, how the interval was computed. Without an interval, the claim
    # goes by the criteria of a pool check, or it could not be computed.
    if row.get("ci_lo") is not None and row.get("ci_hi") is not None:
        meas_ci = f"{est} [{_fmt_num(row.get('ci_lo'))}, {_fmt_num(row.get('ci_hi'))}]"
        interval_kind = str(row.get("interval") or "95% CI").replace("_", "-")
        kicker_right = interval_kind.upper() if "95%" in interval_kind else f"95% CI ({interval_kind})"
    elif row.get("method") == "pool_check":
        meas_ci = f"{est} (deterministic)"
        kicker_right = "DETERMINISTIC CRITERIA"
    else:
        meas_ci = f"{est} (no CI)"
        kicker_right = "DIAGNOSTIC"

    # The independent units, such as ligands or batches, and how many there are.
    unit = str(row.get("resampling_unit") or "-")
    n_units = row.get("n_units")
    unit_text = f"{unit} ({n_units})" if n_units is not None else unit
    method_p = _fmt_method_and_p(row)

    # The details. R squared can be about the values, about their ranks or about pairs, so it says which.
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
        + "".join(_render_warning(w) for w in warnings)
        + "<div class='ci-metrics'>"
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
    """The text below a figure: its caption, and where the data came from.

    `claimcheck.figures` writes five paragraphs beside each figure: the id of the claim, what it says, the result,
    where the data came from, and the caption. The card shows the first three already. A text that does not begin with
    `# ` is somebody's own, and it is shown as it is.
    """
    raw = raw_md.strip()
    if not raw:
        return ""
    if not raw.startswith("# "):
        return f"<div class='commentary'>{html.escape(raw)}</div>"

    # The caption comes first here. It is the last thing in the file, and it may have more than one paragraph.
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
    # With fewer paragraphs than that, show what there is, but neither the id nor the result a second time.
    kept = [p for p in paras[1:] if not p.startswith(("AGREES:", "REFUTED:", "UNVERIFIABLE:"))]
    if kept:
        return f"<div class='commentary'>{html.escape(chr(10).join(kept))}</div>"
    return ""


#: What the dice of the tutorial stand for in drug discovery.
_WHY_DICE_HTML = (
    "<details style='margin-top:6px'><summary style='cursor:pointer;color:var(--accent);font-weight:700'>"
    "Why Dice? How This Maps Directly to Drug Discovery (T002\u2013T004)</summary>"
    "<table style='margin:8px 0 0'>"
    "<thead><tr><th>Dice Lab Concept (T001)</th><th>Drug Discovery Equivalent (T002\u2013T004)</th>"
    "<th>Why the Check Matters</th></tr></thead>"
    "<tbody>"
    "<tr><td>Loaded vs fair die (<code>die_01..die_10</code>)</td>"
    "<td>Virtual screening score vs heavy-atom / random baseline on COVID Moonshot Mpro "
    "(<strong>T002</strong>)</td>"
    "<td>Paired differences (<code>roc_auc_difference</code>, <code>bedroc_difference</code>) cancel shared "
    "library variance.</td></tr>"
    "<tr><td>Independent rolling <code>session</code> (<code>resampling_unit</code>)</td>"
    "<td>Chemical scaffold / <code>series_unit</code> / MD replica (<strong>T002\u2013T003</strong>)</td>"
    "<td>Resampling individual rolls or poses treats correlated repeats as independent and fabricates narrow "
    "CIs.</td></tr>"
    "<tr><td>Felt vs glass surface (<code>mean_diff</code>, <code>pool_check</code>)</td>"
    "<td>Fluorescence vs RapidFire IC50 concordance &amp; within-series <code>pooled_sd</code> "
    "(<strong>T003</strong>)</td>"
    "<td>Hartley F-max &amp; Brown-Forsythe test whether variances across series/surfaces may be pooled at "
    "all.</td></tr>"
    "<tr><td><code>context.toml</code> + <code>results/graph.ttl</code></td>"
    "<td>Croissant, DCAT, RO-Crate &amp; Belief Propagation caveats (<strong>T004</strong>)</td>"
    "<td>Refuted upstream assumptions automatically flag downstream potency/free-energy claims in doubt.</td></tr>"
    "</tbody></table></details>"
)


def _render_how_it_works_panel(in_dice_tutorial: bool) -> str:
    """The panel that explains the three answers that a claim can get, with a small drawing for each.

    The page has it while there are no claims yet, and always in the tutorial with the dice. There it ends with a table
    that says what the dice stand for.
    """
    return (
        "<h2>How Claimcheck Works (Referee Grading AI Claims)</h2>"
        "<section class='card'>"
        "<div class='sub'>Before looking at verdicts, you (or your LLM) pre-register a quantitative prediction "
        "in <code>context.toml</code>. Claimcheck recomputes the 95% confidence interval over declared "
        "<strong>independent resampling units</strong> and grades every claim paired with its data figure:</div>"
        "<div class='how-grid'>"
        "<div class='how-box'>"
        "<div class='how-box-title'><span class='status-dot dot-agrees'>&#9679;</span>"
        "<span class='v-agrees'>GREEN DOT = AGREES / NOT CONTRADICTED</span></div>"
        "<svg viewBox='0 0 240 44' class='ci-svg' aria-hidden='true'>"
        "<rect x='2' y='2' width='236' height='40' fill='#030804' stroke='#144926'/>"
        "<line x1='120' y1='6' x2='120' y2='38' stroke='#9ef5b5' stroke-width='1.5' stroke-dasharray='3,2'/>"
        "<rect x='82' y='13' width='68' height='18' fill='rgba(43,232,107,0.18)' stroke='#2be86b'/>"
        "<line x1='82' y1='22' x2='150' y2='22' stroke='#2be86b' stroke-width='2.5'/>"
        "<circle cx='116' cy='22' r='5' fill='#2be86b'/>"
        "</svg>"
        "<div class='sub' style='margin:6px 0 0'>Predicted line sits inside a narrow 95% CI: the data do not "
        "contradict it. A predicted zone is supported when the entire CI sits inside it.</div>"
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
        "<div class='sub' style='margin:6px 0 0'>Entire 95% CI misses the predicted value or zone: hypothesis is "
        "falsified by the data.</div>"
        "</div>"
        "<div class='how-box'>"
        "<div class='how-box-title'><span class='status-dot dot-unverifiable'>&#9680;</span>"
        "<span class='v-unverifiable'>AMBER DOT = THE DATA CANNOT TELL</span></div>"
        "<svg viewBox='0 0 240 44' class='ci-svg' aria-hidden='true'>"
        "<rect x='2' y='2' width='236' height='40' fill='#030804' stroke='#144926'/>"
        "<rect x='120' y='6' width='114' height='32' fill='rgba(59,255,110,0.08)'/>"
        "<line x1='120' y1='6' x2='120' y2='38' stroke='#3bff6e' stroke-width='1.5' stroke-dasharray='3,2'/>"
        "<rect x='54' y='13' width='136' height='18' fill='rgba(250,178,25,0.18)' stroke='#fab219'/>"
        "<line x1='54' y1='22' x2='190' y2='22' stroke='#fab219' stroke-width='2.5'/>"
        "<circle cx='128' cy='22' r='5' fill='#fab219'/>"
        "</svg>"
        "<div class='sub' style='margin:6px 0 0'>The 95% CI crosses an end of the claimed range or is too wide. "
        "Collect more independent units.</div>"
        "</div>"
        "</div>" + (_WHY_DICE_HTML if in_dice_tutorial else "") + "</section>"
    )


def _resolve_fig_path(root: Path, raw: str | None) -> Path | None:
    """The file behind a path in the index of the figures, or None if it is not there.

    A relative path starts at the project, or else at `figures/claims`.
    """
    if not raw:
        return None
    p = Path(raw)
    if p.is_absolute():
        return p if p.is_file() else None
    for cand in (root / p, root / "figures" / "claims" / p):
        if cand.is_file():
            return cand
    return None


def _figure_for(root: Path, cid: str, fig_index: dict[str, dict[str, Any]]) -> tuple[Path | None, Path | None]:
    """The picture of a claim and the text that belongs to it, each of them None if there is no such file.

    `cid` is the id of the claim. Without one it is `claim_1` for the first claim, as `figures` names the files too.
    """
    # The index that `claimcheck.figures` wrote knows where they are.
    if cid in fig_index:
        entry = fig_index[cid]
        png = _resolve_fig_path(root, entry.get("figure") or entry.get("png"))
        md = _resolve_fig_path(root, entry.get("commentary"))
        if png is not None or md is not None:
            return png, md
    # If that leads to no file, look for files with the id of the claim as their name.
    png = root / "figures" / "claims" / f"{cid}.png"
    md = root / "figures" / "claims" / f"{cid}.commentary.md"
    return (png if png.is_file() else None, md if md.is_file() else None)


@functools.lru_cache(maxsize=1)
def _local_gpu_status() -> str:
    """One line for the live page: the name of this computer, and what its graphics cards are doing.

    It asks `nvidia-smi` once and keeps the answer until the program ends, so the load that it shows may be old.
    """
    exe = shutil.which("nvidia-smi")
    if not exe:
        return f"HOST: {socket.gethostname()} ({platform.machine()}) | GPU: none detected (CPU mode)"
    try:
        r = subprocess.run(
            [exe, "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return f"HOST: {socket.gethostname()} | GPU: nvidia-smi unavailable"
    if r.returncode != 0 or not r.stdout.strip():
        return f"HOST: {socket.gethostname()} | GPU: nvidia-smi reported no device"
    # One line per card. Four of them fit, the others are only counted.
    gpus = [line.strip() for line in r.stdout.strip().splitlines() if line.strip()]
    summary = " ; ".join(gpus[:4]) + (f" (+{len(gpus) - 4} more)" if len(gpus) > 4 else "")
    return f"HOST: {socket.gethostname()} | GPU ({len(gpus)}): {summary}"


def _inline_png(path: Path) -> str:
    """A picture as a `data:` address that holds all of it, so that the page needs no second file."""
    resolved = path.resolve()
    st = resolved.stat()
    key = (str(resolved), st.st_mtime_ns, st.st_size)
    with _PNG_B64_CACHE_LOCK:
        cached = _PNG_B64_CACHE.get(key)
    if cached is not None:
        return cached
    b64 = base64.b64encode(resolved.read_bytes()).decode("ascii")
    uri = f"data:image/png;base64,{b64}"
    # A dict remembers the order in which its keys came, so the first one is the oldest.
    with _PNG_B64_CACHE_LOCK:
        if len(_PNG_B64_CACHE) >= _PNG_B64_CACHE_MAX:
            _PNG_B64_CACHE.pop(next(iter(_PNG_B64_CACHE)), None)
        _PNG_B64_CACHE[key] = uri
    return uri


#: What the links to the tutorials say. A folder that is not in here goes by its own name.
_TUTORIAL_LABELS: dict[str, str] = {
    "T001_loaded_dice_and_claims": "T001: 10-Dice Lab",
    "T002_moonshot_screening_and_paired_ci": "T002: Moonshot Screening",
    "T003_moonshot_replicates_and_uncertainty": "T003: Replicates & Pooling",
    "T004_moonshot_provenance_and_belief": "T004: Provenance & Belief",
    "T005_isoform_selectivity": "T005: Made-Up Enzyme",
    "T001_loaded_dice_and_claims/model_answer": "Sealed: T001 Model Answer",
}


def discover_tutorials(root: Path) -> list[tuple[str, str, Path, bool]]:
    """The tutorials, if a project is one of them. Any other project gets an empty list.

    The page shows them as links at its top. The live server also looks up the name in an address (`?exp=`) here, and
    refuses any name that is not among them.

    Parameters
    ----------
    root
        The folder of the project. It counts as a tutorial if it is in a folder named `tutorials`, or one level deeper.

    Returns
    -------
    list of tuple
        For each tutorial its name in the address, the words of its link, its folder, and whether it is a sealed
        answer, which the page opens only after a question.
    """
    resolved = root.resolve()
    # The answer to the first tutorial is a project too, and it is one level deeper than the others.
    tut_dir: Path | None = None
    for cand in (resolved.parent, resolved.parent.parent):
        if cand.name == "tutorials" and cand.is_dir():
            tut_dir = cand
            break
    if tut_dir is None:
        return []
    # A tutorial is a folder with a declaration and a workflow.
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
    """The bar with the links to the tutorials, or nothing if there are no others.

    On the live page a link asks the server for the other tutorial. In a file it leads to the page of the other
    tutorial, and if that was not made yet, its name stands there without a link.
    """
    items = discover_tutorials(root)
    if len(items) <= 1:
        return ""
    resolved = root.resolve()
    links: list[str] = ["<span style='color:var(--mut);font-weight:700'>TUTORIALS:</span>"]
    for slug, label, path, is_sealed in items:
        active = path == resolved
        cls = "tut-link tut-active" if active else "tut-link"
        # The answer to an exercise asks first, so that nobody opens it by accident.
        confirm_attr = (
            " onclick=\"return confirm('Reveal the sealed T001 model answer? "
            "Only open after finishing your investigation.');\""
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
    """How to draw a line with this status in the belief graph: its colour, its dashes, and its width.

    A solid line is settled, a dashed one is still open. "7 statuses" in `docs/REFERENCE.md` says what each status
    means. Only `reference` is not among them: it is for a node that others are compared with.
    """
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
    """The text on one line, and cut with two dots at the end if it is too long: text in an SVG does not wrap."""
    s = " ".join(str(text).split())
    if len(s) <= max_chars:
        return s
    return s[: max(4, max_chars - 2)].rstrip() + ".."


def _belief_edges(raw_claims: list[dict[str, Any]], claim_anchors: dict[str, str]) -> list[dict[str, str]]:
    """The claims of a belief graph as arrows. A claim that does not name both its ends cannot be drawn."""
    edges: list[dict[str, str]] = []
    for claim in raw_claims:
        sub = str(claim.get("subject") or "").strip()
        obj = str(claim.get("object") or "").strip()
        if not sub or not obj:
            continue
        # The claim of the project that tested this one, and its card on the page, if there is one.
        ref = str(claim.get("recomputed_from") or claim.get("tested_by") or "").strip()
        edges.append(
            {
                "subject": sub,
                "predicate": str(claim.get("predicate") or "depends_on").strip(),
                "object": obj,
                "status": str(claim.get("status") or "by_construction").strip(),
                "evidence": str(claim.get("evidence") or "").strip(),
                "note": str(claim.get("note") or "").strip(),
                "tested_by": ref,
                "anchor": claim_anchors.get(ref, "") if ref else "",
            }
        )
    return edges


def _declared_results(rests_on: Any) -> list[tuple[str, list[str]]]:
    """The results of the project, such as a table, each with the nodes that it rests on.

    The page calls such a result an artefact.
    """
    if not isinstance(rests_on, dict):
        return []
    results: list[tuple[str, list[str]]] = []
    for name, targets in rests_on.items():
        # One node may stand there without a list around it.
        listed = [targets] if isinstance(targets, str) else (targets if isinstance(targets, list) else [])
        named = [str(t).strip() for t in listed]
        results.append((str(name).strip(), [t for t in dict.fromkeys(named) if t]))
    return results


def _belief_nodes(
    raw_nodes: list[dict[str, Any]], edges: list[dict[str, str]], results: list[tuple[str, list[str]]]
) -> dict[str, tuple[str, str]]:
    """The kind and the label of each node: first the declared ones, then those that only a claim or a result names."""
    nodes: dict[str, tuple[str, str]] = {}
    for n in raw_nodes:
        nid = str(n.get("id")).strip()
        nodes.setdefault(nid, (str(n.get("kind") or "method"), str(n.get("label") or nid)))
    for e in edges:
        for nid in (e["subject"], e["object"]):
            nodes.setdefault(nid, ("node", nid))
    for _, targets in results:
        for nid in targets:
            nodes.setdefault(nid, ("node", nid))
    return nodes


def _results_to_draw(
    declared: list[tuple[str, list[str]]], caveats: list[tuple[str, str, str]], nodes: dict[str, tuple[str, str]]
) -> dict[str, list[str]]:
    """The results that get a box, each with the nodes that it rests on.

    `caveats` holds the result, the status and the claim of each caveat. If only the caveats name a result, it is
    linked to the subject of the claim in doubt, and with several claims to the first subject that is a node.
    """
    rests_on = {name: targets for name, targets in declared if name and targets}
    for name, _, claim in caveats:
        subject = claim.split("--", 1)[0].strip() if "--" in claim else ""
        if name not in rests_on and subject in nodes:
            rests_on[name] = [subject]
    return rests_on


def _node_statuses(nodes: dict[str, tuple[str, str]], edges: list[dict[str, str]]) -> dict[str, str]:
    """The status that colours each node, which is the worst among the claims that can cast a doubt on it.

    Usually a doubt lands on the subject, because it leans on the object. It lands on the object of a precondition, on
    both ends of a shared approximation, and for four predicates on neither end. See "13 predicates" in
    `docs/REFERENCE.md`.
    """
    badness = {
        "falsified": 5,
        "contested": 4,
        "untested": 3,
        "assumed": 2,
        "measured": 1,
        "published": 1,
        "by_construction": 0,
    }
    nowhere = {"supersedes", "is_invalidated_by", "dominates_error_of", "displaces_ranking_more_than"}
    worst: dict[str, str] = {}
    for e in edges:
        sub, pred, obj, status = e["subject"], e["predicate"], e["object"], e["status"]
        # Where the doubt does not land on the subject, a claim that holds still gives it a colour if it has none yet.
        if pred == "is_precondition_of":
            in_doubt = [obj]
            if sub not in worst and status in ("measured", "published"):
                worst[sub] = status
        elif pred == "shares_approximation_with":
            in_doubt = [sub, obj]
        elif pred in nowhere:
            in_doubt = []
            if sub not in worst and status in ("measured", "published", "by_construction"):
                worst[sub] = status
        else:
            in_doubt = [sub]
        for nid in in_doubt:
            if badness.get(status, 0) > badness.get(worst.get(nid, ""), -1):
                worst[nid] = status
    # A node that got no status from a claim is shown as true by construction, or as a reference if it is one.
    return {
        nid: worst.get(nid, "reference" if kind == "reference" else "by_construction")
        for nid, (kind, _) in nodes.items()
    }


def _belief_columns(
    shown: list[str], nodes: dict[str, tuple[str, str]], edges: list[dict[str, str]]
) -> list[list[str]]:
    """The nodes in up to four columns. As far as four allow, each is further to the right than those it depends on."""
    # Which node has to be to the left of which.
    order: list[tuple[str, str]] = []
    for e in edges:
        sub, pred, obj = e["subject"], e["predicate"], e["object"]
        if sub != obj and pred != "shares_approximation_with":
            order.append((sub, obj) if pred == "is_precondition_of" else (obj, sub))

    # Push nodes to the right until every link agrees. No node goes further than the fourth column, so this also ends
    # if nodes depend on each other in a circle.
    column = dict.fromkeys(shown, 0)
    moved = True
    while moved:
        moved = False
        for left, right in order:
            further = min(3, column[left] + 1)
            if further > column[right]:
                column[right] = further
                moved = True

    # Without any such link the kind of a node decides: references on the left, methods and strategies on the right.
    if not order:
        by_kind = {"reference": 0, "parameter": 0, "quantity": 0, "method": 2, "strategy": 3}
        column = {nid: by_kind.get(nodes[nid][0], 1) for nid in shown}

    # Leave out the columns that stayed empty. Without any node there is one empty column.
    return [[nid for nid in shown if column[nid] == c] for c in sorted(set(column.values()))] or [[]]


#: The sizes of the belief graph. It is 1160 wide and leaves 24 free on both sides. Above the boxes there is room for
#: the key and the headings. A box is 58 high, and a row of boxes takes 78.
_GRAPH_W, _GRAPH_SIDE, _GRAPH_TOP, _GRAPH_BOTTOM = 1160, 24, 68, 24
_BOX_H, _ROW_H = 58, 78
#: The width of a box, for one to five columns.
_BOX_WIDTHS = {1: 360, 2: 314, 3: 268, 4: 228, 5: 198}
#: The nodes without a link stand in a band at the bottom, this many in a row.
_BAND_COLUMNS = 4

#: The headings above the nodes, for one to four columns.
_COLUMN_HEADINGS = {
    1: ["01 BELIEF NODES"],
    2: ["01 FOUNDATIONS & REFERENCES", "02 DEPENDENT METHODS & CLAIMS"],
    3: ["01 FOUNDATIONS & REFERENCES", "02 CONDITIONS & APPROXIMATIONS", "03 METHODS & STRATEGIES"],
    4: [
        "01 FOUNDATIONS & REFERENCES",
        "02 CONDITIONS & PARAMETERS",
        "03 METHODS & ESTIMATORS",
        "04 CAMPAIGN STRATEGIES",
    ],
}

#: The key to the colours, in one line at the top of the graph.
_GRAPH_KEY_SVG = (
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
    "</g>"
    "<line x1='24' y1='26' x2='1136' y2='26' stroke='var(--line)' stroke-width='1'/>"
)


def _spread(n: int, first: float, last: float) -> list[float]:
    """Places for n boxes, evenly from the first to the last. A single box goes to the middle."""
    if n == 1:
        return [(first + last) / 2.0]
    return [first + (last - first) * i / (n - 1) for i in range(n)]


def _arrow_head(x: float, y: float, side: float, half: float) -> str:
    """The corners of an arrow head with its tip at x, y. `side` is 1 if it comes from the right, and else -1."""
    back = x + 8.0 * side
    return f"{x:.1f},{y:.1f} {back:.1f},{y - half:.1f} {back:.1f},{y + half:.1f}"


def _arrow_shape(
    start: tuple[float, float], end: tuple[float, float], steps: int, number: int, box_w: int
) -> tuple[str, str, float, float]:
    """An arrow from one box to another: its line, the corners of its head, and the place for its label.

    `steps` is how many columns the second box is further to the right, and below zero if it is on the left. Arrows
    between the same columns would lie on top of each other, so each is shifted a little by its `number`.
    """
    (x1, y1), (x2, y2) = start, end

    # Both boxes in the same column: the arrow leaves and arrives on the same side. That is the right one if it has
    # room, and else the left one.
    if steps == 0:
        side = 1.0 if x1 + box_w + 120.0 < _GRAPH_W else -1.0
        sx, sy = (x1 + box_w if side > 0 else x1), y1 + _BOX_H / 2.0
        ex, ey = (x2 + box_w if side > 0 else x2), y2 + _BOX_H / 2.0
        out = (34.0 + (number % 3) * 14.0) * side
        line = f"M {sx:.1f},{sy:.1f} C {sx + out:.1f},{sy:.1f} {ex + out:.1f},{ey:.1f} {ex + 7.0 * side:.1f},{ey:.1f}"
        return line, _arrow_head(ex, ey, side, 4.2), sx + out * 0.82, (sy + ey) / 2.0

    # Otherwise it leaves on the side that faces the second box, and arrives on the side that faces the first one.
    shift = ((number % 5) - 2) * 4.5
    side = -1.0 if steps > 0 else 1.0
    sx, sy = (x1 + box_w if steps > 0 else x1), y1 + _BOX_H / 2.0 + shift
    ex, ey = (x2 if steps > 0 else x2 + box_w), y2 + _BOX_H / 2.0 + shift
    mx = (sx + ex) / 2.0
    # If it passes over a column at about the same height, it would run through a box there. So it takes a bow, up or
    # down.
    bow = (-42.0 if number % 2 == 0 else 42.0) if abs(steps) >= 2 and abs(y1 - y2) < 34.0 else 0.0
    line = f"M {sx:.1f},{sy:.1f} C {mx:.1f},{sy + bow:.1f} {mx:.1f},{ey + bow:.1f} {ex + 7.0 * side:.1f},{ey:.1f}"
    # The curve itself goes only about three quarters as far as the bow, and the label has to be on the curve.
    label_y = (sy + ey) / 2.0 + bow * 0.72 + ((number % 3) - 1) * 7.0
    return line, _arrow_head(ex, ey, side, 4.2), mx, label_y


def _belief_edge_svg(
    number: int,
    edge: dict[str, str],
    node_at: dict[str, tuple[float, float]],
    column_of: dict[str, int],
    box_w: int,
) -> str:
    """A claim as an arrow from its subject to its object. The predicate is on it, and the whole claim is a tooltip."""
    sub, pred, obj, status = edge["subject"], edge["predicate"], edge["object"], edge["status"]
    ref, evidence, note = edge["tested_by"], edge["evidence"], edge["note"]
    steps = column_of[obj] - column_of[sub]
    line, head, x, y = _arrow_shape(node_at[sub], node_at[obj], steps, number, box_w)
    colour, dashes, width = _belief_status_style(status)
    label = _trunc_svg(pred, 22)
    label_w = max(56.0, len(label) * 5.9 + 12.0)
    tooltip = f"{sub} --{pred}--> {obj} [{status}]"
    if ref:
        tooltip += f" (tested by {ref})"
    if evidence or note:
        tooltip += f": {note or evidence}"
    return (
        f"<g class='belief-edge' data-status='{html.escape(status)}' "
        f"data-sub='{html.escape(sub)}' data-obj='{html.escape(obj)}' "
        f"data-pred='{html.escape(pred)}' data-ref='{html.escape(ref)}' "
        f"data-anchor='{html.escape(edge['anchor'])}' "
        f"data-ev='{html.escape(evidence)}' data-note='{html.escape(note)}' "
        "tabindex='0' role='button'>"
        f"<path d='{line}' fill='none' stroke='{colour}' stroke-width='{width}' opacity='0.88'{dashes}/>"
        f"<polygon points='{head}' fill='{colour}'/>"
        f"<rect x='{x - label_w / 2.0:.1f}' y='{y - 8.5:.1f}' width='{label_w:.1f}' height='15' "
        f"fill='#040c06' stroke='{colour}' stroke-width='0.9' opacity='0.94'/>"
        f"<text x='{x:.1f}' y='{y + 2.5:.1f}' text-anchor='middle' font-size='9.2' "
        f"fill='{colour}' font-weight='700'>{html.escape(label)}</text>"
        f"<title>{html.escape(tooltip)}</title></g>"
    )


def _result_status(caveats: list[tuple[str, str]]) -> str:
    """The status that colours a result: falsified if one of its caveats is, assumed with any others, else measured."""
    if any(status == "falsified" for status, _ in caveats):
        return "falsified"
    return "assumed" if caveats else "measured"


def _rests_on_svg(
    result: str,
    targets: list[str],
    caveats: list[tuple[str, str]],
    result_at: tuple[float, float],
    node_at: dict[str, tuple[float, float]],
    box_w: int,
) -> str:
    """A dashed arrow to a result from every node that it rests on. It points the way that a doubt takes."""
    status = _result_status(caveats)
    colour, _, _ = _belief_status_style(status)
    summary = "; ".join(f"[{st}] {claim}" for st, claim in caveats[:3]) or "0 propagated caveats"
    arrows: list[str] = []
    for i, nid in enumerate(targets):
        x, y = node_at[nid]
        sx, sy = x + box_w, y + _BOX_H / 2.0
        ex, ey = result_at[0], result_at[1] + _BOX_H / 2.0 + ((i % 3) - 1) * 5.0
        mx = (sx + ex) / 2.0
        arrows.append(
            f"<g class='belief-edge' data-status='{html.escape(status)}' "
            f"data-sub='{html.escape(result)}' data-obj='{html.escape(nid)}' "
            "data-pred='rests_on' data-ref='' data-anchor='' "
            f"data-ev='{html.escape(summary)}' data-note='Delivered artefact dependency' "
            "tabindex='0' role='button'>"
            f"<path d='M {sx:.1f},{sy:.1f} C {mx:.1f},{sy:.1f} {mx:.1f},{ey:.1f} {ex - 7.0:.1f},{ey:.1f}' "
            f"fill='none' stroke='{colour}' stroke-width='1.4' stroke-dasharray='3 3' opacity='0.82'/>"
            f"<polygon points='{_arrow_head(ex, ey, -1.0, 4.0)}' fill='{colour}'/>"
            f"<title>{html.escape(result)} rests_on {html.escape(nid)} ({html.escape(summary)})</title></g>"
        )
    return "".join(arrows)


def _letters_in_box(box_w: int) -> tuple[int, int]:
    """How many letters of an id and of a label fit into a box: they are about 7.1 and 6.3 wide."""
    return int(box_w / 7.1) - 2, int(box_w / 6.3) - 2


def _belief_node_svg(nid: str, kind: str, label: str, status: str, corner: tuple[float, float], box_w: int) -> str:
    """A node as a box with three lines: its id, its kind and status, and its label."""
    x, y = corner
    colour, dashes, width = _belief_status_style(status)
    id_room, label_room = _letters_in_box(box_w)
    return (
        f"<g class='belief-node' data-nid='{html.escape(nid)}' "
        f"data-kind='{html.escape(kind)}' data-status='{html.escape(status)}' "
        f"data-label='{html.escape(label)}' tabindex='0' role='button'>"
        f"<rect x='{x:.1f}' y='{y:.1f}' width='{box_w}' height='{_BOX_H}' "
        f"fill='var(--card)' stroke='{colour}' stroke-width='{width}'{dashes}/>"
        f"<text x='{x + 8:.1f}' y='{y + 16:.1f}' font-size='10.8' fill='{colour}' "
        f"font-weight='700'>{html.escape(_trunc_svg(nid, id_room))}</text>"
        f"<text x='{x + 8:.1f}' y='{y + 31:.1f}' font-size='9.3' fill='var(--mut)'>"
        f"{html.escape(kind)} &middot; {html.escape(status)}</text>"
        f"<text x='{x + 8:.1f}' y='{y + 46:.1f}' font-size='9.3' fill='var(--fg)'>"
        f"{html.escape(_trunc_svg(label, label_room))}</text>"
        f"<title>{html.escape(nid)} ({html.escape(kind)}, {html.escape(status)}): {html.escape(label)}</title></g>"
    )


def _belief_result_svg(
    result: str, targets: list[str], caveats: list[tuple[str, str]], corner: tuple[float, float], box_w: int
) -> str:
    """A result as a box with a double border: its name, how many doubts it inherits, and what it rests on."""
    x, y = corner
    status = _result_status(caveats)
    colour, _, width = _belief_status_style(status)
    id_room, label_room = _letters_in_box(box_w)
    n_falsified = sum(1 for st, _ in caveats if st == "falsified")
    summary = "0 propagated caveats"
    if caveats:
        summary = f"{n_falsified} falsified, {len(caveats) - n_falsified} open caveat(s)"
    basis = _trunc_svg("rests_on: " + ", ".join(targets), label_room)
    return (
        f"<g class='belief-node' data-nid='{html.escape(result)}' "
        f"data-kind='artefact' data-status='{html.escape(status)}' "
        f"data-label='{html.escape(summary + ' | ' + basis)}' tabindex='0' role='button'>"
        f"<rect x='{x:.1f}' y='{y:.1f}' width='{box_w}' height='{_BOX_H}' "
        f"fill='var(--card)' stroke='{colour}' stroke-width='{width}'/>"
        f"<rect x='{x + 3.5:.1f}' y='{y + 3.5:.1f}' width='{box_w - 7.0:.1f}' height='{_BOX_H - 7.0:.1f}' "
        "fill='none' stroke='var(--line)' stroke-width='1'/>"
        f"<text x='{x + 9:.1f}' y='{y + 17:.1f}' font-size='10.6' fill='{colour}' "
        f"font-weight='700'>{html.escape(_trunc_svg(result, id_room))}</text>"
        f"<text x='{x + 9:.1f}' y='{y + 32:.1f}' font-size='9.3' fill='{colour}'>"
        f"artefact &middot; {html.escape(_trunc_svg(summary, label_room - 6))}</text>"
        f"<text x='{x + 9:.1f}' y='{y + 46:.1f}' font-size='9.2' fill='var(--mut)'>"
        f"{html.escape(basis)}</text>"
        f"<title>Artefact {html.escape(result)} [{html.escape(summary)}] ({html.escape(basis)})</title></g>"
    )


def _unlinked_nodes_svg(unlinked: list[str], nodes: dict[str, tuple[str, str]], top: float) -> str:
    """The band at the bottom of the graph with the declared nodes that have no link."""
    parts = [
        f"<line x1='24' y1='{top:.1f}' x2='1136' y2='{top:.1f}' stroke='var(--line)' stroke-width='1'/>"
        f"<text x='24' y='{top + 18:.1f}' font-size='10' fill='var(--mut)' font-weight='700'>"
        f"UNLINKED DECLARED NODES ({len(unlinked)}):</text>"
    ]
    for i, nid in enumerate(unlinked):
        # The boxes are 266 wide and 16 apart, and a row takes 44.
        row, column = divmod(i, _BAND_COLUMNS)
        x = 24.0 + column * (266.0 + 16.0)
        y = top + 26.0 + row * 44.0
        kind, label = nodes[nid]
        parts.append(
            f"<g class='belief-node' data-nid='{html.escape(nid)}' "
            f"data-kind='{html.escape(kind)}' data-status='by_construction' "
            f"data-label='{html.escape(label)}' tabindex='0' role='button'>"
            f"<rect x='{x:.1f}' y='{y:.1f}' width='266.0' height='36.0' "
            "fill='var(--card)' stroke='var(--line)' stroke-width='1'/>"
            f"<text x='{x + 7:.1f}' y='{y + 15:.1f}' font-size='10' fill='var(--fg)' font-weight='700'>"
            f"{html.escape(_trunc_svg(nid, 30))}</text>"
            f"<text x='{x + 7:.1f}' y='{y + 28:.1f}' font-size='9' fill='var(--mut)'>"
            f"{html.escape(kind)}: {html.escape(_trunc_svg(label, 30))}</text>"
            f"<title>{html.escape(nid)} ({html.escape(kind)}): {html.escape(label)}</title></g>"
        )
    return "".join(parts)


def _belief_filter_html(edges: list[dict[str, str]]) -> str:
    """The buttons above the graph. Each dims the arrows of any other status, and says how many claims have its own."""
    statuses = [e["status"] for e in edges]
    buttons = [
        ("all", "All", len(statuses)),
        ("measured", "Measured", statuses.count("measured") + statuses.count("published")),
        ("falsified", "Falsified", statuses.count("falsified")),
        ("assumed", "Assumed / Contested", statuses.count("assumed") + statuses.count("contested")),
        ("untested", "Untested", statuses.count("untested")),
    ]
    return "".join(
        f"<button type='button' class='belief-tab' aria-selected='{'true' if key == 'all' else 'false'}' "
        f"data-bst='{key}'>{words} ({n})</button>"
        for key, words, n in buttons
    )


def _render_belief_graph_svg(
    belief: dict[str, Any],
    claim_anchors: dict[str, str],
    caveat_rows: list[tuple[str, str, str, str, str]],
) -> str:
    """The belief graph as a drawing, with buttons above it to filter the arrows and a box for details below it.

    A node is something that numbers rest on, such as a method or a parameter. A claim is an arrow between two nodes,
    and its colour says how well the claim is supported. The nodes stand in columns: what others rest on is on the
    left, and the results are on the right. The `data-*` attributes are for the script of the page, which fills the box
    when somebody clicks.
    """
    raw_nodes = [n for n in (belief.get("nodes") or []) if isinstance(n, dict) and str(n.get("id") or "").strip()]
    raw_claims = [c for c in (belief.get("claims") or []) if isinstance(c, dict)]
    if not raw_nodes and not raw_claims and not caveat_rows:
        return ""

    # What there is to draw: the claims, the nodes, and the results with their caveats. A caveat that names no result
    # has `-` in its place, and it is only in the table below the drawing.
    edges = _belief_edges(raw_claims, claim_anchors)
    declared = _declared_results(belief.get("rests_on"))
    nodes = _belief_nodes(raw_nodes, edges, declared)
    statuses = _node_statuses(nodes, edges)
    caveats = [(str(result).strip(), status, claim) for result, status, claim, _, _ in caveat_rows]
    caveats = [caveat for caveat in caveats if caveat[0] not in ("", "-")]
    rests_on = _results_to_draw(declared, caveats, nodes)
    caveats_of = {
        result: [(status, claim) for name, status, claim in caveats if name == result] for result in rests_on
    }

    # Nodes with a link go into the columns, the others into a band at the bottom. If nothing is linked at all, the
    # first twelve go into the columns, so that the drawing is not empty.
    linked = {nid for e in edges for nid in (e["subject"], e["object"])}.union(*rests_on.values())
    shown = [nid for nid in nodes if nid in linked] or list(nodes)[:12]
    columns = _belief_columns(shown, nodes, edges)
    column_of = {nid: i for i, column in enumerate(columns) for nid in column}
    unlinked = [nid for nid in nodes if nid not in column_of]

    # The sizes. The results have a column of their own on the right. The more columns there are, the narrower are the
    # boxes, and the longest column sets the height.
    n_columns = len(columns) + (1 if rests_on else 0)
    box_w = _BOX_WIDTHS[n_columns]
    most = max(1, len(rests_on), *map(len, columns))
    graph_h = max(210, _GRAPH_TOP + most * _ROW_H + _GRAPH_BOTTOM)
    band_h = 36 + math.ceil(len(unlinked) / _BAND_COLUMNS) * 44 + 10 if unlinked else 0

    # Where each box goes, as its upper left corner.
    column_x = _spread(n_columns, _GRAPH_SIDE, _GRAPH_W - _GRAPH_SIDE - box_w)
    lowest = graph_h - _GRAPH_BOTTOM - _BOX_H
    node_at: dict[str, tuple[float, float]] = {}
    for i, column in enumerate(columns):
        for nid, y in zip(column, _spread(len(column), _GRAPH_TOP, lowest), strict=True):
            node_at[nid] = (column_x[i], y)
    rows = _spread(len(rests_on), _GRAPH_TOP, lowest)
    result_at = {result: (column_x[-1], y) for result, y in zip(rests_on, rows, strict=True)}

    svg = [
        "<svg xmlns='http://www.w3.org/2000/svg' class='belief-svg' id='belief-graph-svg' "
        f"width='{_GRAPH_W}' height='{graph_h + band_h}' viewBox='0 0 {_GRAPH_W} {graph_h + band_h}' "
        "role='img' aria-label='Directed belief and caveat propagation graph'>",
        _GRAPH_KEY_SVG,
    ]
    headings = _COLUMN_HEADINGS[len(columns)] + ([f"0{n_columns} DELIVERED ARTEFACTS"] if rests_on else [])
    for x, heading in zip(column_x, headings, strict=True):
        svg.append(
            f"<text x='{x + box_w / 2.0:.1f}' y='45' text-anchor='middle' font-size='10.5' fill='var(--accent)' "
            f"font-weight='700'>{html.escape(heading)}</text>"
            f"<line x1='{x:.1f}' y1='51' x2='{x + box_w:.1f}' y2='51' stroke='var(--line)' stroke-width='1'/>"
        )

    # The arrows come first, so that the boxes lie on top of them.
    for i, e in enumerate(edges):
        svg.append(_belief_edge_svg(i, e, node_at, column_of, box_w))
    for result, targets in rests_on.items():
        svg.append(_rests_on_svg(result, targets, caveats_of[result], result_at[result], node_at, box_w))
    for nid in shown:
        svg.append(_belief_node_svg(nid, *nodes[nid], statuses[nid], node_at[nid], box_w))
    for result, targets in rests_on.items():
        svg.append(_belief_result_svg(result, targets, caveats_of[result], result_at[result], box_w))
    if unlinked:
        svg.append(_unlinked_nodes_svg(unlinked, nodes, graph_h + 6.0))
    svg.append("</svg>")

    return (
        "<div id='belief-graph-panel'>"
        "<div class='sub'><strong>Directed Belief &amp; Caveat Propagation Graph</strong> "
        "(click any node, artefact, or directed edge to inspect provenance and jump to its adjudicated claim "
        "card)</div>"
        "<div class='belief-filter' id='belief-filter-bar'>" + _belief_filter_html(edges) + "</div>"
        "<div class='belief-svg-wrap'>" + "".join(svg) + "</div>"
        "<div class='belief-inspector' id='belief-inspector'>"
        "Click any node, delivered artefact, or directed edge above to inspect belief triples, propagated caveats, "
        "and linked claim verdicts."
        "</div>"
        "</div>"
    )


def _claim_triple(claim: dict[str, Any]) -> str:
    """A claim of the belief graph on one line: `subject --predicate--> object`."""
    return f"{claim.get('subject', '?')} --{claim.get('predicate', '?')}--> {claim.get('object', '?')}"


def _caveat_row(result: Any, caveat: dict[str, Any]) -> tuple[str, str, str, str, str]:
    """A caveat as a row: the result, the status, the claim in doubt, the claim that tested it, and the reason."""
    return (
        str(result),
        str(caveat.get("status", "-")),
        str(caveat.get("claim") or _claim_triple(caveat)),
        str(caveat.get("recomputed_from") or caveat.get("tested_by") or ""),
        str(caveat.get("why") or caveat.get("evidence") or ""),
    )


def _caveat_rows(belief: dict[str, Any]) -> list[tuple[str, str, str, str, str]]:
    """The caveats of a belief graph as rows: first those in the list `caveats`, then those in `deliveries`."""
    rows: list[tuple[str, str, str, str, str]] = []
    listed = belief.get("caveats")
    if isinstance(listed, list):
        rows += [_caveat_row(cv.get("artefact", "-"), cv) for cv in listed if isinstance(cv, dict)]
    deliveries = belief.get("deliveries")
    if isinstance(deliveries, dict):
        for result, delivery in deliveries.items():
            if isinstance(delivery, dict):
                rows += [_caveat_row(result, cv) for cv in delivery.get("caveats") or [] if isinstance(cv, dict)]
    return rows


def _claim_link(ref: str, claim_anchors: dict[str, str]) -> str:
    """A link to the card of the claim that did the test, or only its name if the page has no such card."""
    if not ref:
        return "-"
    anchor = claim_anchors.get(ref)
    return f"<a href='#{html.escape(anchor)}'>{html.escape(ref)}</a>" if anchor else html.escape(ref)


def _caveat_table(rows: list[tuple[str, str, str, str, str]], claim_anchors: dict[str, str]) -> str:
    """The table of the results and the doubts that each inherits, or nothing if there are none."""
    if not rows:
        return ""
    lines = "".join(
        "<tr>"
        f"<td><code>{html.escape(result)}</code></td>"
        f"<td><span class='badge {'v-refuted' if status == 'falsified' else 'v-unverifiable'}'>"
        f"{html.escape(status)}</span></td>"
        f"<td><code>{html.escape(claim)}</code></td>"
        f"<td>{_claim_link(ref, claim_anchors)}</td>"
        f"<td>{html.escape(why)}</td>"
        "</tr>"
        for result, status, claim, ref, why in rows
    )
    return (
        "<div class='sub'><strong>Deliveries &amp; Propagated Caveats</strong></div>"
        "<div class='table-wrap'><table><thead><tr>"
        "<th>Artefact</th><th>Status</th><th>Belief Triple</th><th>Linked Claim</th><th>Rationale</th>"
        f"</tr></thead><tbody>{lines}</tbody></table></div>"
    )


def _belief_claim_table(claims: list[Any], claim_anchors: dict[str, str]) -> str:
    """The table of the claims in the belief graph with their statuses and evidence, or nothing if there are none."""
    if not claims:
        return ""
    lines: list[str] = []
    for claim in claims:
        if not isinstance(claim, dict):
            continue
        status = str(claim.get("status", "-"))
        badge = "v-refuted" if status == "falsified" else "v-unverifiable"
        if status in ("measured", "published"):
            badge = "v-agrees"
        ref = str(claim.get("recomputed_from") or claim.get("tested_by") or "")
        lines.append(
            "<tr>"
            f"<td><code>{html.escape(_claim_triple(claim))}</code></td>"
            f"<td><span class='badge {badge}'>{html.escape(status)}</span></td>"
            f"<td>{_claim_link(ref, claim_anchors)}</td>"
            f"<td>{html.escape(str(claim.get('evidence') or claim.get('note') or '-'))}</td>"
            "</tr>"
        )
    return (
        "<div class='sub'><strong>Belief Graph Relations</strong></div>"
        "<div class='table-wrap'><table><thead><tr>"
        "<th>Triple</th><th>Status</th><th>Tested By</th><th>Evidence</th>"
        f"</tr></thead><tbody>{''.join(lines)}</tbody></table></div>"
    )


def _render_belief_section(belief: dict[str, Any], claim_anchors: dict[str, str]) -> str:
    """The section on what rests on what: the drawing, a table of caveats, a table of claims, and all of it as JSON.

    `claim_anchors` leads from a claim, by its id or as `x ~ y`, to its card further down on the page.
    """
    nodes = belief.get("nodes") or []
    bclaims = belief.get("claims") or []
    open_qs = belief.get("open_questions") or []
    caveat_rows = _caveat_rows(belief)
    drawing = _render_belief_graph_svg(belief, claim_anchors, caveat_rows)
    tables = _caveat_table(caveat_rows, claim_anchors) + _belief_claim_table(bclaims, claim_anchors)

    # A graph that was made from the claims says so in the heading. Keys that begin with `_` are notes for this page,
    # and the JSON leaves them out.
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
        + drawing
        + tables
        + "<details style='margin-top:8px'><summary style='cursor:pointer;color:var(--mut)'>"
        f"Inspect full belief graph JSON ({html.escape(heading_src)})</summary>"
        "<pre style='margin:8px 0 0;white-space:pre-wrap;max-height:420px;overflow:auto;"
        f"font-size:12px;background:#030704;border:1px solid var(--line);padding:8px'>{full_json}</pre>"
        "</details></section>"
    )


def _has_belief_content(doc: dict[str, Any] | None) -> bool:
    """Whether a belief graph has anything in it. One without a node, a claim or a result is not worth a section."""
    if not isinstance(doc, dict):
        return False
    return bool(
        doc.get("nodes") or doc.get("claims") or doc.get("caveats") or doc.get("deliveries") or doc.get("rests_on")
    )


def _starter_belief(result: str) -> dict[str, Any]:
    """The belief graph of a project without claims. Two nodes say what comes next: the datasets, then the claims."""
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
        "rests_on": {result: ["preregistered_claims"]},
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
                "artefact": result,
                "rests_on": ["preregistered_claims"],
                "claim": "preregistered_claims --depends_on--> declared_datasets",
                "status": "untested",
                "recomputed_from": "",
                "why": "No adjudicated claims exist yet in results/claims.json.",
            }
        ],
    }


def _dataset_labels(ctx_doc: dict[str, Any], claims: dict[str, Any]) -> dict[str, str]:
    """What the box of each dataset says: its name, its origin, and the number of rows if the results have it."""
    labels: dict[str, str] = {}
    computed = claims.get("datasets")
    if isinstance(computed, dict):
        for name, info in computed.items():
            if isinstance(info, dict):
                rows = f", {info['rows']} rows" if info.get("rows") is not None else ""
                labels[str(name)] = f"{name} ({info.get('origin') or 'dataset'}{rows})"
    for declared in ctx_doc.get("datasets") or []:
        if isinstance(declared, dict) and declared.get("id"):
            name = str(declared["id"])
            labels.setdefault(name, f"{name} ({declared.get('origin') or 'declared'})")
    return labels


def _datasets_of(row: dict[str, Any]) -> list[str]:
    """The datasets of a claim's two columns. If it does not name them, they stand before the dot in `x` and `y`."""
    names = [
        str(row.get(f"{axis}_dataset") or str(row.get(axis) or "").split(".", 1)[0]).strip() for axis in ("x", "y")
    ]
    return [name for name in dict.fromkeys(names) if name]


def _derive_provenance_belief(
    root: Path,
    ctx_doc: dict[str, Any],
    claims: dict[str, Any],
) -> dict[str, Any]:
    """A belief graph made from the claims, for a project that has not written one in `context.toml`.

    Each claim rests on the datasets of its columns, and one result, the verdicts, rests on the claims. A refuted
    claim becomes a caveat on that result, and so does one without a verdict, unless it is a control.
    """
    proj_raw = (
        str(
            claims.get("project")
            or ((ctx_doc.get("project") or {}).get("name") if isinstance(ctx_doc.get("project"), dict) else "")
            or root.name
        ).strip()
        or "project"
    )
    art_name = f"{proj_raw}_verdicts"
    rels = [r for r in (claims.get("relationships") or []) if isinstance(r, dict)]
    if not rels:
        return _starter_belief(art_name)
    labels = _dataset_labels(ctx_doc, claims)

    # A claim without an id is called after its place in the file, as on its card.
    named = [(str(r.get("id") or f"claim_{i}"), r) for i, r in enumerate(rels, start=1)]
    # More than twelve claims would be hard to read. The refuted ones come first, then the controls, then the others,
    # and within each group they stay in their order.
    selected = sorted(
        named, key=lambda item: 0 if item[1].get("verdict") == "refuted" else (1 if _is_control(item[1]) else 2)
    )[:12]
    claim_ids = {cid for cid, _ in selected}

    # One node for each claim and each dataset, and a link from the claim to its datasets. Two claims can share a
    # dataset, but it is still one node, with the label that it got first.
    nodes: dict[str, dict[str, str]] = {}
    bclaims: list[dict[str, str]] = []
    caveats: list[dict[str, Any]] = []
    open_qs: list[dict[str, str]] = []
    primary_nids: list[str] = []
    control_nids: list[str] = []
    for cid, r in selected:
        is_ctl = _is_control(r)
        kind = "condition" if is_ctl else "method"
        nodes.setdefault(cid, {"id": cid, "kind": kind, "label": _claim_statement(r)})
        (control_nids if is_ctl else primary_nids).append(cid)

        datasets = _datasets_of(r)
        if not datasets:
            datasets = ["declared_inputs"]
            labels.setdefault("declared_inputs", "Declared project inputs")

        # The verdict as a status of the graph. No verdict means that the claim is still untested.
        verdict = str(r.get("verdict") or "unverifiable").strip().lower()
        st = "measured" if verdict == "agrees" else ("falsified" if verdict == "refuted" else "untested")
        pred = "is_validated_against" if is_ctl else "depends_on"
        why = str(r.get("why") or verdict)

        for dsid in datasets:
            # A claim can have the same name as a dataset, but they are two nodes.
            ds_nid = f"data:{dsid}" if dsid in claim_ids else dsid
            label = labels.get(dsid, f"Dataset {dsid}")
            nodes.setdefault(ds_nid, {"id": ds_nid, "kind": "reference", "label": label})
            triple = f"{cid} --{pred}--> {ds_nid}"
            link = {"claim": triple, "subject": cid, "predicate": pred, "object": ds_nid, "status": st}
            bclaims.append({**link, "evidence": why, "note": "", "recomputed_from": cid})
            if st == "untested":
                open_qs.append(link)
            # A control without a verdict is no reason to doubt the result, but a refuted one is.
            if st == "falsified" or (st == "untested" and not is_ctl):
                caveats.append(
                    {
                        "artefact": art_name,
                        "rests_on": [cid],
                        "claim": triple,
                        "status": st,
                        "recomputed_from": cid,
                        "why": why,
                    }
                )

    # The verdicts rest on the claims, and on the controls only if there is nothing else.
    rests_targets = primary_nids if primary_nids else control_nids
    src_note = "auto-derived from context.toml + results/claims.json"
    if len(rels) > len(selected):
        src_note += f"; {len(selected)} of {len(rels)} claims shown"
    return {
        "_derived_from": src_note,
        "nodes": list(nodes.values()),
        "claims": bclaims,
        "rests_on": {art_name: rests_targets},
        "open_questions": open_qs,
        "caveats": caveats,
    }


def _resolve_belief_graph(root: Path, claims: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """The belief graph to draw, and the error if `context.toml` or its `[belief]` table does not load.

    That table comes first, then `results/belief.json`, then a graph made from the claims, for which `context.toml` has
    to be there. With an error there is no graph at all: an older one would hide that the table is broken.
    """
    ctx_path = root / "context.toml"
    ctx_doc: dict[str, Any] | None = None
    try:
        if ctx_path.is_file():
            ctx_doc = tomllib.loads(ctx_path.read_text(encoding="utf-8"))
        if ctx_doc and ctx_doc.get("belief"):
            from claimcheck import belief as _belief

            live_doc = _belief.BeliefGraph.from_project(root).report()
            if _has_belief_content(live_doc):
                return live_doc, ""
    except Exception as exc:
        # Other people may get the page, so the message does not say where on this computer the project is.
        return None, f"{type(exc).__name__}: {exc}".replace(f"{root.parent}/", "")

    belief_path = root / "results" / "belief.json"
    disk_belief: dict[str, Any] | None = None
    if belief_path.is_file():
        try:
            loaded = json.loads(belief_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                disk_belief = loaded
        except (OSError, json.JSONDecodeError):
            disk_belief = None
    if _has_belief_content(disk_belief):
        return disk_belief, ""

    if isinstance(ctx_doc, dict):
        return _derive_provenance_belief(root, ctx_doc, claims), ""

    return None, ""


def _render_graph_section(root: Path) -> str:
    """The section on the files for other programs: `graph.ttl`, `croissant.json` and `dcat.ttl`.

    Only `graph.ttl` is shown with its text. Without any of the three there is no section.
    """
    graph_path = root / "results" / "graph.ttl"
    croissant_path = root / "results" / "croissant.json"
    dcat_path = root / "results" / "dcat.ttl"
    if not (graph_path.is_file() or croissant_path.is_file() or dcat_path.is_file()):
        return ""
    ttl_text = graph_path.read_text(encoding="utf-8") if graph_path.is_file() else ""
    ttl_lines = [ln for ln in ttl_text.splitlines() if ln.strip()]
    prefixes = [ln for ln in ttl_lines if ln.startswith("@prefix")]
    # How many things of each kind the graph has. Turtle writes `x a sc:Dataset` to say that x is a dataset.
    type_counts: dict[str, int] = {}
    for m in re.finditer(r"\ba\s+([A-Za-z0-9_]+:[A-Za-z0-9_]+)", ttl_text):
        kind = m.group(1).split(":", 1)[-1]
        type_counts[kind] = type_counts.get(kind, 0) + 1

    # The other two files only get a count: tables and columns for Croissant, lines for DCAT.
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
            "font-size:12px;background:#030704;border:1px solid var(--line);padding:8px'>"
            f"{html.escape(ttl_text)}</pre>"
            "</details>"
            if ttl_text
            else "<div class='nofig'>results/graph.ttl has not been built yet. "
            "Run Snakemake target <code>all</code>.</div>"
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
    """The picture of one claim in its box, as HTML.

    A page that is saved as a file carries the picture inside it, so that the file can be sent to somebody. A page from
    the server gives only an address, with the time of the last change in it. A browser keeps the pictures it has seen,
    and a new address makes it fetch a changed one again.
    """
    alt = html.escape(cid)
    if not inline_figures:
        # For a claim, the server hands out only PNG files that lie directly in figures/claims, after following links.
        # A picture from anywhere else goes into the page itself, as in a saved one.
        claims_fig_dir = (root / "figures" / "claims").resolve()
        resolved_png = png_path.resolve()
        if resolved_png.parent == claims_fig_dir and resolved_png.suffix.lower() == ".png":
            st = resolved_png.stat()
            exp_q = f"&exp={urllib.parse.quote(active_exp)}" if active_exp else ""
            src = f"/figures/claims/{urllib.parse.quote(resolved_png.name)}?v={st.st_mtime_ns}{exp_q}"
            return f"<div class='figbox'><img src='{src}' alt='{alt}' decoding='async'></div>"
    return f"<div class='figbox'><img src='{_inline_png(png_path)}' alt='{alt}'></div>"


#: Shown in place of a finishing time if there is none to give. A guess would look like a measurement.
_NO_STAGE_ETA = "no ETA: no finished task to measure"


def _fmt_hms(seconds: float | None) -> str:
    """A length of time such as `1d 2:03:04` (days, hours, minutes, seconds), or `-` if it is not known."""
    if seconds is None or not math.isfinite(seconds):
        return "-"
    total_s = max(0, round(seconds))
    days, rem = divmod(total_s, 86400)
    hrs, rem = divmod(rem, 3600)
    mins, secs = divmod(rem, 60)
    return (f"{days}d " if days else "") + f"{hrs}:{mins:02d}:{secs:02d}"


def _fmt_local_stamp(epoch: float | None) -> str:
    """Date and time on the clock of this computer, from seconds since 1970. Empty if it is not known."""
    if epoch is None or not math.isfinite(epoch):
        return ""
    return datetime.fromtimestamp(epoch).strftime("%Y-%m-%d %H:%M")


def _fmt_local_clock(epoch: float | None) -> str:
    """Hour and minute on the clock of this computer, from seconds since 1970. Empty if it is not known."""
    if epoch is None or not math.isfinite(epoch):
        return ""
    return datetime.fromtimestamp(epoch).strftime("%H:%M")


def _parse_iso_epoch(raw: Any) -> float | None:
    """Seconds since 1970 for a date in ISO 8601 form, or None if it is not one.

    A plain number counts as seconds since 1970 already. A date without a time zone counts as UTC, because the keys
    that this reads (`written_utc` and `start_utc`) promise that.
    """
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
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


def _makespan_seconds(running_rem: list[float], queued_durations: list[float], slots: int) -> float:
    """The time until the last task ends, if each waiting task starts as soon as one of the `slots` is free.

    With two slots, one running task and three waiting ones of a minute each take two minutes.

    >>> _makespan_seconds([60.0], [60.0, 60.0, 60.0], 2)
    120.0
    """
    # For each slot the time at which it is free. The running tasks hold theirs until they end.
    n_slots = max(int(slots or 0), len(running_rem), 1)
    workers = [max(0.0, float(r)) for r in running_rem] + [0.0] * (n_slots - len(running_rem))
    heapq.heapify(workers)
    # The next task always goes to the slot that is free first.
    for dur in queued_durations:
        earliest = heapq.heappop(workers)
        heapq.heappush(workers, earliest + max(0.0, float(dur)))
    return max(workers) if workers else 0.0


def _resolve_glob(base: Path, pattern: str) -> list[Path]:
    """The files that match a pattern such as `work/*.done`, sorted. It starts at `base` unless it is absolute."""
    pat = pattern if os.path.isabs(pattern) else str(base / pattern)
    return [Path(p) for p in sorted(glob.glob(pat))]


def _extract_receipt_seconds(doc: dict[str, Any]) -> float | None:
    """How long a task took, from the receipt it left, or None if the receipt does not say.

    Programs give this time different names, so several are tried. If there is none, the times of the `calls` that the
    receipt lists are added up.
    """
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


def _count_csv_data_rows(csv_path: Path) -> int | None:
    """How many rows a table has below its header, without empty lines. None if the file cannot be read."""
    try:
        with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader, None)
            if header is None:
                return 0
            return sum(1 for row in reader if row)
    except (OSError, csv.Error):
        return None


def _state_tag_html(state: str) -> str:
    """The coloured tag with the state of a stage. A state that has no colour gets that of "not started"."""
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
    """A small progress bar. `label` is what a screen reader says instead of it."""
    clamped = max(0.0, min(100.0, float(pct)))
    return (
        f"<span class='pbar' role='img' aria-label='{html.escape(label)}'><i style='width:{clamped:.1f}%'></i></span>"
    )


def _locate_stages_source(root: Path, stages_path: Path | None = None) -> Path | None:
    """The file that describes the stages of the simulations, or None. If one is given, only that one counts."""
    if stages_path is not None:
        cand = Path(stages_path).resolve()
        return cand if cand.is_file() else None
    for rel in ("results/campaign_status.json", "stages.toml"):
        cand = root / rel
        if cand.is_file():
            return cand
    return None


def _finished_task_times(root: Path, pattern: str) -> tuple[list[float], list[float]]:
    """How long each finished task took, and when it ended, from the receipts that match `pattern`.

    A receipt is a small JSON file that a task leaves when it is finished. One that is damaged still counts as a
    finished task: it only gives no duration.
    """
    durations: list[float] = []
    ends: list[float] = []
    for path in _resolve_glob(root, pattern):
        try:
            ends.append(path.stat().st_mtime)
            doc = json.loads(path.read_text(encoding="utf-8"))
            seconds = _extract_receipt_seconds(doc) if isinstance(doc, dict) else None
            if seconds is not None:
                durations.append(seconds)
        except (OSError, ValueError):
            continue
    return durations, ends


def _number_of_tasks(root: Path, st: dict[str, Any], n_outputs: int) -> int:
    """The number of tasks in a stage, from its task file if it has one, else from `total_tasks`.

    If that gives none, each output counts as one task. A stage without outputs is then a single task.
    """
    total = int(st.get("total_tasks") or 0)
    tasks_file = str(st.get("tasks_file") or "")
    if tasks_file and (root / tasks_file).is_file():
        text = (root / tasks_file).read_text(encoding="utf-8", errors="replace")
        n_lines = sum(1 for line in text.splitlines() if line.strip())
        total = max(0, n_lines - 1) if st.get("tasks_file_header") else n_lines
    return total if total > 0 else max(n_outputs, 1)


def _stage_receipt_time(root: Path, raw: Any) -> float | None:
    """The time in the receipt of a whole stage, or None if there is no receipt that can be read.

    It is taken from `written_utc`, or else from `start_utc`. If that gives no date, the time of the file counts.
    """
    path = root / str(raw)
    if not raw or not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        written = _parse_iso_epoch(doc.get("written_utc") or doc.get("start_utc")) if isinstance(doc, dict) else None
        return path.stat().st_mtime if written is None else written
    except (OSError, ValueError):
        return None


def _stage_eta(
    durations: list[float], *, n_running: int, n_left: int, slots: int, unit: str, now_ts: float
) -> dict[str, Any]:
    """When a stage should be ready, if the tasks that are left take as long as the finished ones did.

    The average gives the time, the fastest and the slowest task give the range. A running task counts with its whole
    time, because nothing says how far it is. Without any `durations` the time is None, and a `reason` says why.
    """
    if not durations:
        return {"eta_epoch": None, "reason": _NO_STAGE_ETA, "basis": _NO_STAGE_ETA}
    mean_s, min_s, max_s = sum(durations) / len(durations), min(durations), max(durations)
    n_running = min(n_running, n_left)
    rem_s, low_s, high_s = (
        _makespan_seconds([task_s] * n_running, [task_s] * (n_left - n_running), slots)
        for task_s in (mean_s, min_s, max_s)
    )
    return {
        "eta_epoch": now_ts + rem_s,
        "low_epoch": now_ts + low_s,
        "high_epoch": now_ts + high_s,
        "seconds": rem_s,
        "basis": (
            f"Measured {mean_s:.1f} s/task over {len(durations)} finished {unit} "
            f"(range {min_s:.1f} to {max_s:.1f} s) across {slots} slot(s)."
        ),
    }


def _evaluate_toml_stage(root: Path, st: dict[str, Any], idx: int, now_ts: float) -> dict[str, Any]:
    """One stage of `stages.toml` with its state, its progress and the time when it should be ready."""
    sid = str(st.get("id") or f"stage_{idx:02d}")
    unit = str(st.get("unit") or "tasks")
    slots = max(1, int(st.get("concurrency") or 1))

    # The files that the stage has to produce. Each entry is a pattern, so it can match several files.
    outputs = [str(p) for p in (st.get("outputs") or [])]
    output_files = [_resolve_glob(root, pattern) for pattern in outputs]
    all_outputs_present = bool(outputs) and all(output_files)

    # The files that its finished tasks leave behind.
    receipt_glob = str(st.get("task_receipts_glob") or "")
    durations, receipt_times = _finished_task_times(root, receipt_glob) if receipt_glob else ([], [])
    done_glob = str(st.get("done_glob") or "")
    done_files = _resolve_glob(root, done_glob) if done_glob else []

    # How many tasks are finished: by the files that mark them, else by the receipts, else by the outputs.
    total_tasks = _number_of_tasks(root, st, len(outputs))
    if done_glob:
        n_done = len(done_files)
    elif receipt_times:
        n_done = len(receipt_times)
    elif all_outputs_present:
        n_done = total_tasks
    else:
        n_done = sum(1 for files in output_files if files)
    done_tasks = min(n_done, total_tasks)

    # A task that runs and a stage that waits in a queue show it by a file, too.
    running_glob = str(st.get("running_glob") or "")
    running_files = _resolve_glob(root, running_glob) if running_glob else []
    queued_file = str(st.get("queued_file") or "")

    # A stage is done when all its tasks are finished. If they leave no files of their own, its outputs decide.
    if done_tasks >= total_tasks and (all_outputs_present or done_glob or receipt_glob):
        state = "done"
    elif running_files:
        state = "running"
    elif queued_file and _resolve_glob(root, queued_file):
        state = "queued"
    elif done_tasks > 0:
        state = "stopped"
    else:
        state = "not started"

    n_left = total_tasks - done_tasks
    eta = None
    if state in ("running", "queued") and n_left > 0:
        eta = _stage_eta(durations, n_running=len(running_files), n_left=n_left, slots=slots, unit=unit, now_ts=now_ts)

    # The oldest of all these files counts as the beginning of the stage, and the newest as its end.
    files = [path for found in (*output_files, done_files, running_files) for path in found]
    times = receipt_times + [path.stat().st_mtime for path in files if path.exists()]
    receipt_time = _stage_receipt_time(root, st.get("receipt"))
    if receipt_time is not None:
        times.append(receipt_time)

    sources = [receipt_glob, done_glob, str(st.get("tasks_file") or ""), *outputs]
    return {
        "id": sid,
        "label": str(st.get("label") or sid),
        "group": str(st.get("group") or ""),
        "state": state,
        "pct": 100.0 * done_tasks / total_tasks,
        "done": done_tasks,
        "total": total_tasks,
        "unit": unit,
        "start_text": _fmt_local_stamp(min(times)) if times else "",
        "when_start": str(st.get("when_start") or st.get("starts_when") or ""),
        "end_text": _fmt_local_stamp(max(times)) if state == "done" and times else "",
        "eta": eta,
        "planned_budget": str(st.get("planned_budget") or ""),
        "purpose": str(st.get("purpose") or st.get("description") or ""),
        "experiment": str(st.get("experiment") or ""),
        "results_csv": str(st.get("results_csv") or ""),
        "sources": [s for s in sources if s],
    }


def _evaluate_toml_stages(root: Path, toml_path: Path, *, now: float | None = None) -> dict[str, Any]:
    """Every stage in `stages.toml` with its state, its progress and the time when it should be ready.

    `load_stage_progress` explains the file. All of this comes from the files that the tasks leave behind.
    """
    now_ts = time.time() if now is None else float(now)
    try:
        cfg = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ProjectError(f"{toml_path} is not valid TOML: {exc}") from None
    raw_camp = cfg.get("campaign")
    camp: dict[str, Any] = raw_camp if isinstance(raw_camp, dict) else {}
    raw_stages = cfg.get("stages") or cfg.get("stage") or []
    stages = [(idx, st) for idx, st in enumerate(raw_stages, start=1) if isinstance(st, dict)]
    # Look at the numbers here, where the name of the file is known, so that a mistake can name it.
    for _, st in stages:
        for key in ("total_tasks", "concurrency"):
            try:
                int(st.get(key) or 0)
            except (TypeError, ValueError, OverflowError):
                raise ProjectError(f"{toml_path}: `{key}` must be a whole number, not {st[key]!r}") from None
    return {
        "title": str(camp.get("title") or camp.get("name") or root.name),
        "summary": str(camp.get("summary") or ""),
        "source_path": str(toml_path),
        "stages": [_evaluate_toml_stage(root, st, idx, now_ts) for idx, st in stages],
    }


def _normalize_status_json_stages(root: Path, json_path: Path) -> dict[str, Any]:
    """The stages in `campaign_status.json`, in the same form as those from `stages.toml`.

    The program that writes this file works out states and times itself, so here they are only taken over.
    """
    doc = _read_json(json_path)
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
            # Without numbers the whole stage counts as a single task.
            done_n = 1 if state == "done" else 0
            tot_n = 1
            pct = 100.0 if state == "done" else 0.0
        records.append(
            {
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
            }
        )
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
    """Say how far the simulations behind a project are, and when they should be ready.

    The file `stages.toml` in the project folder describes them as stages. A stage is a number of tasks, such as the
    windows of a free energy calculation. How far it is can be seen from the files that its tasks leave behind::

        [campaign]
        title = "Binding of two ligands"

        [[stages]]
        id = "windows"
        label = "Umbrella windows"
        total_tasks = 40
        concurrency = 4                                  # how many run at the same time
        task_receipts_glob = "work/*.receipt.json"       # one for each finished task: {"wall_seconds": 5400}
        running_glob = "work/*.running"                  # one for each task that runs now

    These keys can be used as well:

    - `tasks_file`: a list with one task per line, in place of `total_tasks`. If its first line is a header, say so
      with `tasks_file_header = true`.
    - `done_glob`: the files that mark finished tasks, if it is not the receipts that do.
    - `outputs`: the files that the stage produces. If its tasks leave no files of their own, it is done once all of
      these are there.
    - `queued_file`: a file that is there while the stage waits in a queue.
    - `receipt`: a JSON file about the stage as a whole, with the date in `written_utc`.
    - `experiment` and `results_csv`: the project folder with the claims of this stage, and a table with its results.
    - `when_start`, `planned_budget`, `unit` and `purpose`: text for the page.

    A program that follows the simulations itself can write `results/campaign_status.json` in place of this file, with
    the stages in a list `timeline`. If both are there, `campaign_status.json` is read.

    Parameters
    ----------
    root : Path
        The project folder. Paths in the file start here.
    stages_path : Path, optional
        Another file to read instead, in either of the two forms.
    now : float, optional
        The present time, in seconds since 1970. It is taken from the clock if it is left out.

    Returns
    -------
    dict or None
        The `title`, the `summary`, the file it comes from (`source_path`) and the `stages`. None if there is no such
        file. The `state` of a stage is "done", "running", "queued", "stopped" (some tasks are finished and none is
        running) or "not started". Its `eta` is filled in while it runs or waits in a queue. Both are copied as they
        are from a `campaign_status.json`, which can have other states, such as "stale".

    Raises
    ------
    ProjectError
        If the file is not valid TOML or JSON, or has text where a number belongs.
    """
    src = _locate_stages_source(root, stages_path)
    if src is None:
        return None
    if src.suffix.lower() == ".json":
        return _normalize_status_json_stages(root, src)
    return _evaluate_toml_stages(root, src, now=now)


def _render_stage_eta_html(st: dict[str, Any]) -> str:
    """When a stage ended or should be ready, as HTML, with what that rests on.

    If there is no such time, the page says so and shows the planned budget, if there is one.
    """
    state = str(st.get("state") or "not started")
    if state == "done":
        end_t = str(st.get("end_text") or "")
        return f"<span>{html.escape(end_t)} (finished)</span>" if end_t else "<span>finished</span>"
    eta = st.get("eta")
    budget = str(st.get("planned_budget") or "")
    budget_note = (
        f"<div class='sub' style='margin:2px 0 0'>planned budget: {html.escape(budget)}</div>" if budget else ""
    )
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


def _measured_eta(st: dict[str, Any]) -> float | None:
    """When a stage should be ready, in seconds since 1970, or None if there is no measured time for that."""
    eta = st.get("eta")
    return _finite_float(eta.get("eta_epoch")) if isinstance(eta, dict) else None


def _overall_eta(stages: list[dict[str, Any]]) -> str:
    """When the last stage should be ready, as a text for the top of the section.

    That can only be said if each stage that is left has a measured time.
    """
    unfinished = [_measured_eta(s) for s in stages if s.get("state") != "done"]
    if not unfinished:
        return "ALL STAGES FINISHED"
    measured = [eta for eta in unfinished if eta is not None]
    if len(measured) < len(unfinished):
        return "no overall ETA: waiting for finished tasks in unstarted stages"
    return f"OVERALL ETA {_fmt_local_stamp(max(measured))}"


def _render_stage(idx: int, s: dict[str, Any]) -> tuple[str, str]:
    """One stage as a card and as a table row. The card is a short overview that leads to the row."""
    sid = str(s.get("id") or f"s{idx}")
    label = str(s.get("label") or sid)
    state = str(s.get("state") or "not started")
    pct = float(s.get("pct") or 0.0)
    done_n = int(s.get("done") or 0)
    tot_n = int(s.get("total") or 1)
    unit = str(s.get("unit") or "tasks")
    when_start = str(s.get("when_start") or "")

    # Below its bar, the card says when the stage is ready, or else what it waits for.
    if state == "done":
        short_eta = "finished"
    elif (eta := _measured_eta(s)) is not None:
        short_eta = f"ETA {s['eta'].get('eta_text') or _fmt_local_stamp(eta)}"
    else:
        short_eta = f"Starts: {when_start}" if when_start else _NO_STAGE_ETA
    step_cls = "stage-step stage-step-running" if state == "running" else "stage-step"
    card = (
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

    # The row says the same in more detail, and names the files that are watched.
    if start_txt := str(s.get("start_text") or ""):
        start_cell = html.escape(start_txt)
    elif when_start:
        start_cell = f"<span class='sub'>Starts: {html.escape(when_start)}</span>"
    else:
        start_cell = "<span class='sub'>not started</span>"
    detail_html = html.escape(str(s.get("purpose") or ""))
    if srcs := ", ".join(str(x) for x in (s.get("sources") or [])):
        detail_html += (
            "<div class='sub' style='margin:2px 0 0;font-size:11px;word-break:break-all'>"
            f"files: {html.escape(srcs)}</div>"
        )
    row = (
        f"<tr id='stage-row-{html.escape(sid)}'>"
        f"<td><strong>[{idx:02d}] {html.escape(label)}</strong></td>"
        f"<td>{_state_tag_html(state)}</td>"
        f"<td><strong>{pct:.1f}%</strong> ({done_n} of {tot_n} {html.escape(unit)}){_pbar_html(pct, label)}</td>"
        f"<td>{start_cell}</td>"
        f"<td>{_render_stage_eta_html(s)}</td>"
        f"<td>{detail_html}</td>"
        "</tr>"
    )
    return card, row


def _render_stage_progress_section(stage_doc: dict[str, Any] | None) -> str:
    """The section on how far the simulations are: a card and a table row for each stage. Empty if there are none."""
    if not stage_doc or not stage_doc.get("stages"):
        return ""
    # How much is done over all stages, counted in tasks.
    stages: list[dict[str, Any]] = stage_doc["stages"]
    states = [s.get("state") for s in stages]
    totals = [max(1, int(s.get("total") or 1)) for s in stages]
    tot_units = sum(totals)
    done_units = sum(min(int(s.get("done") or 0), total) for s, total in zip(stages, totals, strict=True))
    overall_pct = 100.0 * done_units / tot_units
    overall_eta_str = _overall_eta(stages)

    cards_and_rows = [_render_stage(idx, s) for idx, s in enumerate(stages, start=1)]
    summary_txt = str(stage_doc.get("summary") or "")
    summary_div = f"<div class='sub' style='margin-bottom:8px'>{html.escape(summary_txt)}</div>" if summary_txt else ""
    return (
        "<h2 id='sec-stages'>Campaign Stage Progress &amp; Live ETAs</h2>"
        "<section class='card' id='panel-stages'>"
        "<div class='stage-hero'>"
        f"<div class='stage-pct-big'>{overall_pct:.1f}% COMPLETE</div>"
        "<div class='sub'>"
        f"<strong>{states.count('done')} of {len(stages)} stages done</strong> &middot; "
        f"{done_units} of {tot_units} stage units finished &middot; "
        f"{states.count('running')} running &middot; {states.count('queued')} queued &middot; "
        f"{html.escape(overall_eta_str)}"
        "</div></div>"
        f"{summary_div}"
        "<div class='stage-bar-outer' role='progressbar' "
        f"aria-valuenow='{overall_pct:.1f}' aria-valuemin='0' aria-valuemax='100'>"
        f"<i class='stage-bar-inner' style='width:{max(0.0, min(100.0, overall_pct)):.1f}%'></i></div>"
        "<div class='stage-rail'>" + "".join(card for card, _ in cards_and_rows) + "</div>"
        "<div class='table-wrap'><table><thead><tr>"
        "<th>Stage</th><th>State</th><th>% Completion</th><th>Started / When Starts</th>"
        "<th>Finished / Live ETA</th><th>Purpose &amp; Watched Files</th>"
        "</tr></thead><tbody>" + "".join(row for _, row in cards_and_rows) + "</tbody></table></div>"
        "<div class='sub' style='margin:4px 0 0;font-size:11.5px'>Stage manifest: "
        f"{html.escape(Path(str(stage_doc.get('source_path', ''))).name)}</div>"
        "</section>"
    )


def _discover_sim_figures(root: Path, stage_doc: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The pictures of the simulations, newest first, each with the text about it.

    They are the PNG files under `figures/` of this project and of the projects that the stages name, without the
    pictures of the claims. The text comes from a file beside the picture: `a.commentary.md` belongs to `a.png`.
    """
    # The folders to look in: this project first, and each of the others once.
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
            # The page puts the name of the picture above the text, so a heading in the first line is left out.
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
            items.append(
                {
                    "exp": exp_name,
                    "name": str(png.relative_to(fdir)),
                    # Its address on the live page. Its place in this list would not do: every new picture moves it.
                    "key": hashlib.sha256(os.fsencode(rpng)).hexdigest()[:16],
                    "png_path": rpng,
                    "commentary_path": str(md) if md.is_file() else "",
                    "description": desc,
                    "mtime": mtime,
                    "mtime_ns": mtime_ns,
                }
            )
    items.sort(key=lambda x: (-float(x["mtime"]), str(x["exp"]), str(x["name"])))
    return items


#: For how many hours a result counts as new. If you change this, change the "6H" on the badges and the "6h" in
#: `_EXPIRY_JS` as well.
_LATEST_WINDOW_HOURS = 6
_LATEST_WINDOW_S = _LATEST_WINDOW_HOURS * 3600


def _fmt_age_short(seconds: float) -> str:
    """A length of time in minutes, or in hours and minutes: `45m`, `2h 5m`."""
    mins = int(max(0.0, seconds) // 60)
    return f"{mins // 60}h {mins % 60}m" if mins >= 60 else f"{mins}m"


def _claim_counts(project: Path) -> tuple[int, int, list[int], float]:
    """The claims of a project: how many it makes, how many are checked, how they came out, and when that was.

    How they came out is a list of three numbers: agrees, refuted, unverifiable. A file that is missing or broken
    counts as empty, so that it does not break the whole page. Without a `claims.json` the time is 0.
    """
    n_declared = n_checked = 0
    verdicts = [0, 0, 0]
    checked_at = 0.0
    context_path = project / "context.toml"
    if context_path.is_file():
        with contextlib.suppress(OSError, ValueError):
            n_declared = len(tomllib.loads(context_path.read_text(encoding="utf-8")).get("relationships") or [])
    claims_path = project / "results" / "claims.json"
    if claims_path.is_file():
        with contextlib.suppress(OSError, ValueError):
            checked_at = claims_path.stat().st_mtime
            doc = _read_json(claims_path)
            counts = doc.get("verdicts") or {}
            verdicts = [int(counts.get(verdict) or 0) for verdict in ("agrees", "refuted", "unverifiable")]
            n_checked = len(doc.get("relationships") or [])
    return n_declared, n_checked, verdicts, checked_at


def _render_stage_results(
    root: Path, s: dict[str, Any], *, inline_figures: bool, now_ts: float
) -> tuple[float, str, str]:
    """What a stage has found so far: the time of the newest file, a table row, and an entry for the list of news.

    The entry is empty if the results are not new.
    """
    exp_raw = str(s.get("experiment") or "").strip()
    csv_raw = str(s.get("results_csv") or "").strip()
    project = (root / exp_raw).resolve() if exp_raw else root
    name = html.escape(project.name if exp_raw else str(s.get("id", "")))
    label = html.escape(str(s.get("label", "")))
    n_declared, n_checked, (n_agrees, n_refuted, n_unverifiable), updated = _claim_counts(project)
    verdicts_html = (
        f"<span class='v-agrees'>{n_agrees}</span> / <span class='v-refuted'>{n_refuted}</span> / "
        f"<span class='v-unverifiable'>{n_unverifiable}</span>"
    )

    # How far the table of the simulation is.
    csv_note = "-"
    if csv_raw:
        csv_path = root / csv_raw
        if csv_path.is_file():
            n_rows = _count_csv_data_rows(csv_path)
            csv_note = html.escape(f"{'cannot be read' if n_rows is None else f'{n_rows:,} rows'} ({csv_path.name})")
            with contextlib.suppress(OSError):
                updated = max(updated, csv_path.stat().st_mtime)
        else:
            csv_note = html.escape(f"pending ({csv_path.name})")

    badge = entry = ""
    expires = updated + _LATEST_WINDOW_S
    if expires >= now_ts:
        time_left = _fmt_age_short(expires - now_ts)
        badge = f" <span class='st-tag' data-expires='{int(expires)}'>LATEST &lt;6H ({time_left} left)</span>"
        entry = (
            f"<li data-expires='{int(expires)}'><code>{name}</code> ({label}): "
            f"<strong>{n_checked}/{n_declared}</strong> adjudicated [{verdicts_html}], "
            f"{csv_note} &middot; updated {_fmt_local_stamp(updated)} (stays in latest for {time_left})</li>"
        )
    row = (
        "<tr>"
        f"<td><code>{name}</code>{badge}</td>"
        f"<td>{label}</td>"
        f"<td>{n_checked} / {n_declared}</td>"
        f"<td>{verdicts_html}</td>"
        f"<td>{csv_note}</td>"
        # A saved page may be sent to others, so it does not say where the folder is on this computer.
        f"<td class='sub'>{html.escape(project.name if inline_figures else str(project))}</td>"
        "</tr>"
    )
    return updated, row, entry


def _render_sim_figure(
    item: dict[str, Any], *, inline_figures: bool, active_exp: str, now_ts: float
) -> tuple[str, str]:
    """One picture of a simulation with its text, as a card, and as an entry for the list of news.

    The entry is empty if the picture is not new.
    """
    name = html.escape(f"{item['exp']}/{item['name']}")
    # As with the claims, a saved page carries the picture inside it, and a live one gives its address.
    if inline_figures:
        img_src = _inline_png(item["png_path"])
        source = f"{item['exp']}/figures/{item['name']}"
    else:
        exp_q = f"&exp={urllib.parse.quote(active_exp)}" if active_exp else ""
        img_src = f"/figures/sim/{item['key']}.png?v={item['mtime_ns']}{exp_q}"
        source = str(item["png_path"])

    drawn = float(item["mtime"])
    badge = entry = ""
    expires = drawn + _LATEST_WINDOW_S
    if expires >= now_ts:
        badge = f" &middot; <span class='st-tag' data-expires='{int(expires)}'>LATEST &lt;6H</span>"
        entry = (
            f"<li data-expires='{int(expires)}'><a href='#sim-fig-{item['key']}'><code>{name}</code></a> "
            f"&middot; figure drawn {_fmt_local_stamp(drawn)} "
            f"(stays in latest for {_fmt_age_short(expires - now_ts)})</li>"
        )
    description = item["description"] or (
        "No description. To add one, write it in a file with the same name that ends in .commentary.md."
    )
    card = (
        f"<div class='sim-card' id='sim-fig-{item['key']}'>"
        "<div class='panel-kicker'>"
        f"<span>{html.escape(item['exp'])}{badge}</span>"
        f"<span>{_fmt_local_stamp(drawn)}</span>"
        "</div>"
        f"<div class='figbox'><img src='{img_src}' alt='{name}' loading='lazy' decoding='async'></div>"
        f"<div><strong>{html.escape(item['name'])}</strong></div>"
        f"<div class='commentary'>{html.escape(description)}</div>"
        f"<div class='commentary-prov'>Source: {html.escape(source)}</div>"
        "</div>"
    )
    return card, entry


def _render_latest_panel(entries: list[str]) -> str:
    """The list of what came in during the last hours, or a sentence that nothing did."""
    if not entries:
        return (
            "<div id='latest-6h-panel' style='border:1px solid var(--line);background:var(--panel);"
            "padding:8px 12px;margin-bottom:12px'>"
            "<div class='sub' style='margin:0'>"
            f"No new stage results or figures in the last {_LATEST_WINDOW_HOURS} hours. "
            "New outputs appear here automatically sorted by recency and remain for "
            f"{_LATEST_WINDOW_HOURS} hours.</div></div>"
        )
    return (
        "<div id='latest-6h-panel' style='border:1px solid var(--accent);background:var(--panel);"
        "padding:10px 12px;margin-bottom:12px'>"
        "<div class='panel-kicker'>"
        f"<span>LATEST RESULTS (LAST {_LATEST_WINDOW_HOURS} HOURS, ORDERED BY RECENCY)</span>"
        f"<span id='latest-6h-count'>{len(entries)} active item(s) &middot; "
        f"auto-expire after {_LATEST_WINDOW_HOURS}h</span></div>"
        "<ul id='latest-6h-list' style='margin:8px 0 0 18px;padding:0;font-size:12.5px'>"
        + "".join(entries)
        + "</ul></div>"
    )


def _render_sim_results_section(
    root: Path,
    stage_doc: dict[str, Any] | None,
    *,
    inline_figures: bool,
    active_exp: str = "",
    now: float | None = None,
) -> str:
    """The section with the results of the simulations, as HTML: what is new, a table of the projects, the pictures.

    What came in during the last hours is also in a list at the top. Each entry there carries the time at which it is
    no longer new (`data-expires`), so that a page that stays open can take it off by itself. The section is empty if
    the stages name no results and there are no pictures.
    """
    now_ts = time.time() if now is None else float(now)
    sim_figs = _discover_sim_figures(root, stage_doc)
    rows: list[tuple[float, str]] = []
    news: list[tuple[float, str]] = []

    # One row for each project that the stages name, and one more for each further table of it. A stage that names only
    # a table gets a row as well.
    seen: set[tuple[Path, str]] = set()
    for s in (stage_doc or {}).get("stages") or []:
        exp_raw = str(s.get("experiment") or "").strip()
        csv_raw = str(s.get("results_csv") or "").strip()
        if exp_raw:
            project = (root / exp_raw).resolve()
            if (project, csv_raw) in seen:
                continue
            seen |= {(project, csv_raw), (project, "")}
        elif not csv_raw:
            continue
        updated, row, entry = _render_stage_results(root, s, inline_figures=inline_figures, now_ts=now_ts)
        rows.append((updated, row))
        if entry:
            news.append((updated, entry))
    if not sim_figs and not rows:
        return ""

    cards: list[str] = []
    for item in sim_figs:
        card, entry = _render_sim_figure(item, inline_figures=inline_figures, active_exp=active_exp, now_ts=now_ts)
        cards.append(card)
        if entry:
            news.append((float(item["mtime"]), entry))

    # The newest comes first, in the list and in the table. The pictures are in this order already.
    news.sort(key=lambda item: -item[0])
    rows.sort(key=lambda item: -item[0])
    table_html = ""
    if rows:
        table_html = (
            "<div class='table-wrap'><table><thead><tr>"
            "<th>Experiment</th><th>Stage</th><th>Adjudicated / Declared</th>"
            "<th>Agrees / Refuted / Unverifiable</th><th>Simulation Table</th><th>Directory</th>"
            "</tr></thead><tbody>" + "".join(row for _, row in rows) + "</tbody></table></div>"
        )
    grid_html = f"<div class='sim-grid'>{''.join(cards)}</div>" if cards else ""
    # Without stages the pictures are whatever lies in the project's `figures` folder.
    simulation = "Simulation " if (stage_doc or {}).get("stages") else ""
    return (
        f"<h2 id='sec-sim-results'>{simulation}Figures, Results &amp; Descriptions</h2>"
        "<section class='card'>"
        f"{_render_latest_panel([entry for _, entry in news])}"
        f"{table_html}"
        f"{grid_html}"
        "</section>"
    )


def _read_json(path: Path, kinds: tuple[type, ...] = (dict,)) -> Any:
    """The JSON document in `path`. One that is broken or not of these `kinds` is an error that names the file."""
    doc = read_json(path)
    if not isinstance(doc, kinds):
        raise ProjectError(f"{path} does not hold a JSON object")
    return doc


def _unique_name(base: str, taken: set[str]) -> str:
    """This name, with a number behind it if it is taken already. It counts as taken from now on."""
    name = base
    number = 2
    while name in taken:
        name = f"{base}_{number}"
        number += 1
    taken.add(name)
    return name


def _claim_anchors(rels: list[dict[str, Any]]) -> list[str]:
    """For each claim the name by which a link reaches its card.

    It comes from the id. What is not a letter, a digit, - or _ becomes a dash.
    """
    taken: set[str] = set()
    ids = [str(r.get("id") or f"claim_{i}") for i, r in enumerate(rels, start=1)]
    return [_unique_name(f"claim-{re.sub(r'[^A-Za-z0-9_-]+', '-', cid)}", taken) for cid in ids]


def _figure_index(root: Path) -> dict[str, dict[str, Any]]:
    """Which picture belongs to which claim, as `figures` wrote it down when it drew them."""
    idx_path = root / "figures" / "claims" / "index.json"
    if not idx_path.is_file():
        return {}
    raw_idx = _read_json(idx_path, (dict, list))
    entries = raw_idx if isinstance(raw_idx, list) else raw_idx.get("figures", [])
    return {str(entry["id"]): entry for entry in entries if isinstance(entry, dict) and entry.get("id")}


def _project_questions(root: Path) -> list[dict[str, Any]]:
    """The questions that the verdicts leave open now, and the answers that are written down for them.

    `results/proposals.json` has questions too, but they are as old as the last run of `propose`.
    """
    if not (root / "results" / "claims.json").is_file():
        return []
    from claimcheck import propose as _propose

    return _propose.extract_questions(root)


def _render_claim_row(r: dict[str, Any], cid: str, anchor: str) -> str:
    """One claim as a row in the table of all claims, with a link to its card."""
    target = r["claimed_range"] if r.get("claimed_range") is not None else r.get("claimed")
    ci = f"[{_fmt_num(r.get('ci_lo'))}, {_fmt_num(r.get('ci_hi'))}]" if r.get("ci_lo") is not None else ""
    unit_text = str(r.get("resampling_unit") or "-")
    if r.get("n_units") is not None:
        unit_text = f"{unit_text} ({r['n_units']})"
    # The p value of a share depends on the share it is compared with (`p_null`), so that one is shown beside it.
    p_text = _fmt_num(r.get("p_value"))
    if r.get("p_value") is not None and r.get("p_null") is not None:
        p_text = f"{p_text} (vs {_fmt_num(r['p_null'])})"
    return (
        "<tr>"
        f"<td>{_status_dot_html(r)} <a href='#{html.escape(anchor)}'>{html.escape(cid)}</a></td>"
        f"<td>{html.escape(str(r.get('method', '')))}</td>"
        f"<td>{_render_mini_ci_svg(r)}</td>"
        f"<td>{html.escape(_fmt_num(target))}</td>"
        f"<td>{html.escape(_fmt_num(r.get('estimate')))} {html.escape(ci)}</td>"
        f"<td>{html.escape(unit_text)}</td>"
        f"<td>{html.escape(p_text)}</td>"
        f"<td>{html.escape(_fmt_num(r.get('r_squared')))}</td>"
        f"<td><span class='badge {_badge_class(r)}'>{html.escape(_badge_label(r))}</span></td>"
        "</tr>"
    )


def _render_claim_card(
    r: dict[str, Any], cid: str, anchor: str, *, fig_html: str, commentary_html: str, warnings: list[dict[str, Any]]
) -> str:
    """One claim as a card: the picture with the text about it, and beside it the interval with the ruling."""
    return (
        f"<section class='card' id='{html.escape(anchor)}'>"
        "<div class='card-head'>"
        "<div class='card-title-wrap'>"
        f"{_status_dot_html(r)}"
        f"<span class='cid'>{html.escape(cid)}</span>"
        f"<span class='claim-stmt'>{html.escape(_claim_statement(r))}</span>"
        "</div>"
        f"<span class='badge {_badge_class(r)}'>{html.escape(_badge_label(r))}</span>"
        "</div>"
        "<div class='card-grid'>"
        "<div class='fig-panel'>"
        "<div class='panel-kicker'>"
        "<span>DATA FIGURE</span>"
        f"<span>figures/claims/{html.escape(cid)}.png</span>"
        "</div>"
        f"{fig_html}"
        f"{commentary_html}"
        "</div>"
        f"{_render_ci_box(r, warnings)}"
        "</div></section>"
    )


def _render_claims(
    root: Path,
    rels: list[dict[str, Any]],
    *,
    fig_index: dict[str, dict[str, Any]],
    warnings: list[dict[str, Any]],
    inline_figures: bool,
    active_exp: str,
) -> tuple[str, str, dict[str, str]]:
    """The table of all claims, the section with their cards, and which card belongs to which claim.

    The last one is for the links in the belief graph, which names a claim by its id or by the two columns it compares.
    All three are empty if there are no claims.
    """
    if not rels:
        return "", "", {}
    rows: list[str] = []
    cards: list[str] = []
    anchors: dict[str, str] = {}
    for i, (r, anchor) in enumerate(zip(rels, _claim_anchors(rels), strict=True), start=1):
        cid = str(r.get("id") or f"claim_{i}")
        anchors[cid] = anchor
        anchors.setdefault(f"{r.get('x', '')} ~ {r.get('y', '')}", anchor)
        rows.append(_render_claim_row(r, cid, anchor))

        png_path, md_path = _figure_for(root, cid, fig_index)
        commentary = md_path.read_text(encoding="utf-8") if md_path is not None else ""
        # `claim_1` is the claim that comes first, and that can be another one since the figures were drawn. The text
        # that `figures` writes beside a figure says whose result it shows.
        if not r.get("id") and commentary.startswith(f"# {cid}\n") and result_line(r) not in commentary:
            png_path, commentary = None, ""
        if png_path is not None:
            fig_html = _figure_img_html(root, png_path, cid, inline_figures=inline_figures, active_exp=active_exp)
        else:
            fig_html = (
                f"<div class='nofig'>[no figure rendered at figures/claims/{html.escape(cid)}.png] "
                "To draw it, run <code>python -m claimcheck.figures .</code> in the project folder.</div>"
            )
        commentary_html = _format_commentary_html(commentary) if commentary else ""
        own_warnings = [w for w in warnings if r.get("id") and str(w.get("claim")) == cid]
        cards.append(
            _render_claim_card(
                r, cid, anchor, fig_html=fig_html, commentary_html=commentary_html, warnings=own_warnings
            )
        )
    table = (
        "<h2 id='sec-claims'>All Claims Overview (Confidence Intervals at a Glance)</h2>"
        "<div class='table-wrap'><table><thead><tr>"
        "<th>Claim</th><th>Method</th><th>95% CI vs Prediction</th>"
        "<th>Predicted</th><th>Measured &amp; 95% CI</th>"
        "<th>Unit (N)</th><th>p</th><th>R2</th><th>Verdict</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )
    return table, "<h2>Claims: Data Figure &amp; Confidence Interval Verdict</h2>" + "".join(cards), anchors


def _render_other_warnings(rels: list[dict[str, Any]], warnings: list[dict[str, Any]]) -> str:
    """The warnings that are on no card, as a section of their own. Empty if there are none.

    A card shows the warnings that give the id of its claim. Without an id a warning names only the two columns, and
    several claims can compare the same ones. A claim that was taken out of `context.toml` has no card, and neither has
    a best-practice check.
    """
    ids = {str(r["id"]) for r in rels if r.get("id")}
    others = [w for w in warnings if str(w.get("claim")) not in ids]
    if not others:
        return ""
    return (
        "<h2 id='sec-warnings'>Other Warnings</h2><section class='card'>"
        + "".join(
            f"<div class='sub'><code>{html.escape(str(w.get('claim') or '?'))}</code></div>{_render_warning(w)}"
            for w in others
        )
        + "</section>"
    )


def _render_answer(answer: dict[str, Any]) -> str:
    """The answer to a question: the proposed experiment, what it would cost, and the claim to register for it."""
    cost = answer.get("expected_cost")
    next_claim = answer.get("next_claim_toml")
    return (
        "<div style='border-left:2px solid var(--ok);padding-left:10px'>"
        "<div><strong>Proposed experiment</strong> "
        f"<span class='sub'>({html.escape(str(answer.get('answered_by', 'operator')))}, "
        f"{html.escape(str(answer.get('answered_at', '')))})</span></div>"
        f"<div>{html.escape(str(answer.get('proposed_experiment', '')))}</div>"
        + (f"<div class='sub'>Expected cost: {html.escape(str(cost))}</div>" if cost else "")
        + (
            "<pre style='margin:6px 0 0;white-space:pre-wrap;font-size:12px;color:var(--fg)'>"
            f"{html.escape(str(next_claim))}</pre>"
            if next_claim
            else ""
        )
        + "</div>"
    )


def _render_open_question(question_id: str, suggestion: str) -> str:
    """What a question without an answer shows instead: what claimcheck suggests, and how to answer it."""
    from claimcheck.propose import answer_command

    return (
        (
            "<div style='border-left:2px solid var(--warn);padding-left:10px;margin-bottom:8px'>"
            "<div><strong>Claimcheck suggestion</strong></div>"
            f"<div>{html.escape(suggestion)}</div></div>"
            if suggestion
            else ""
        )
        + "<div class='nofig'>No answer yet. "
        f"To write one yourself, run <code>{html.escape(answer_command(question_id))}</code> in the project folder. "
        "To ask a language model instead, run <code>python -m claimcheck.propose . --llm</code>.</div>"
    )


def _render_questions_section(questions: list[dict[str, Any]]) -> str:
    """The section with the questions, a card for each. Empty if there are none."""
    cards: list[str] = []
    for q in questions:
        answer = q.get("answer")
        if answer:
            answer_html = _render_answer(answer)
            badge = "<span class='badge v-agrees'>answered</span>"
        else:
            answer_html = _render_open_question(str(q.get("id", "")), str(q.get("suggested_experiment") or ""))
            badge = "<span class='badge v-unverifiable'>open</span>"
        cards.append(
            "<section class='card'>"
            "<div class='card-head'>"
            f"<span class='cid'>{html.escape(str(q.get('id', '')))} "
            f"<span class='sub'>[{html.escape(str(q.get('kind', '')))}]</span></span>"
            f"{badge}</div>"
            "<div class='card-grid'>"
            f"<div><strong>Question</strong><div>{html.escape(str(q.get('question', '')))}</div></div>"
            f"<div>{answer_html}</div>"
            "</div></section>"
        )
    return "<h2>Open Questions and Proposed Experiments</h2>" + "".join(cards) if cards else ""


def _default_provider(api_token: str) -> str:
    """The language model that the form offers first.

    One that was set up for the server with `CLAIMCHECK_LLM_PROVIDER` or `CLAIMCHECK_LLM_URL` has to come first: with
    Claude Code in its place, a click would send the project to Anthropic. An unknown provider becomes Ollama, which
    runs on this computer. A saved page has no server behind it, so there the environment does not count.
    """
    from claimcheck import propose as _propose

    default_provider = "claude-cli" if shutil.which("claude") else "ollama"
    if api_token and (_propose._setting("CLAIMCHECK_LLM_URL") or _propose._setting("CLAIMCHECK_LLM_PROVIDER")):
        named = _propose._environment_provider()
        default_provider = named if named in _propose.DEFAULT_ENDPOINTS else "ollama"
    return default_provider


#: The language models that the form offers: what the server is told, and what the list shows.
_PROVIDER_CHOICES = {
    "claude-cli": "Claude Code CLI (no API key)",
    "anthropic": "Anthropic API (Claude)",
    "ollama": "Local Ollama (localhost:11434)",
    "openai": "OpenAI / Compatible API",
    "gemini": "Google Gemini API",
}


def _render_llm_section(default_provider: str, *, serve_cmd: str) -> str:
    """The form that asks a language model, and the commands that do the same without it."""
    from claimcheck import propose as _propose

    default_models = ", ".join(f"{prov} {mdl}" for prov, mdl in _propose.DEFAULT_MODELS.items())
    options = "".join(
        f"<option value='{val}'{' selected' if val == default_provider else ''}>{html.escape(label)}</option>"
        for val, label in _PROVIDER_CHOICES.items()
    )
    return (
        "<h2 id='sec-llm'>Connect Your LLM / Experiment Advisor</h2>"
        "<section class='card'>"
        "<div class='sub'>Requests from <code>[ASK LLM]</code> route through the local dashboard server "
        "(<code>POST /api/ask</code>, no browser CORS errors). Choose <strong>Claude Code CLI</strong> to use "
        "your local <code>claude</code> login with no API key, or pick Anthropic / OpenAI / Gemini / Ollama. "
        "An empty model or address box stands for <code>CLAIMCHECK_LLM_MODEL</code> and "
        "<code>CLAIMCHECK_LLM_URL</code> if the server has them for that provider, else for the provider's "
        f"own address and its default model ({html.escape(default_models)}).</div>"
        "<div class='llm-grid'>"
        "<div><label for='cc-provider'>Provider</label>"
        f"<select id='cc-provider'>{options}</select></div>"
        "<div><label for='cc-model'>Model (optional for Claude CLI)</label>"
        "<input id='cc-model' type='text' placeholder='default'></div>"
        "<div><label for='cc-url'>Endpoint URL (optional)</label>"
        "<input id='cc-url' type='text' placeholder='default'></div>"
        "<div><label for='cc-key'>API Key (blank for CLI / env var)</label>"
        "<input id='cc-key' type='password' placeholder='optional (an address you type needs its own)'></div>"
        "</div>"
        "<div style='margin:8px 0'>"
        "<label for='cc-prompt'>Ask your LLM to design or explain the next experiment</label>"
        "<textarea id='cc-prompt' rows='3'>"
        "Given the current claimcheck dashboard state, propose the next experiment "
        "and the [[relationships]] block to register in context.toml.</textarea></div>"
        "<div style='display:flex;gap:10px;align-items:center;flex-wrap:wrap'>"
        "<button id='cc-ask' type='button'>[ASK LLM]</button>"
        "<span id='cc-status' class='sub'>Ready.</span>"
        "</div>"
        "<pre id='cc-reply' style='margin:10px 0 0;white-space:pre-wrap;font-size:12.5px;"
        "border-top:1px solid var(--line);padding-top:8px'></pre>"
        "<details style='margin-top:10px'>"
        "<summary style='cursor:pointer;color:var(--mut)'>"
        "How to connect Claude CLI / Ollama / Gemini / OpenAI / Anthropic</summary>"
        "<pre style='margin:8px 0 0;white-space:pre-wrap;font-size:12px;color:var(--mut)'>"
        "# 1. Live dashboard server (enables [ASK LLM] above without CORS):\n"
        f"{html.escape(serve_cmd)}\n\n"
        "# 2. Gemini / OpenAI / Anthropic / Ollama via CLI:\n"
        "ANTHROPIC_API_KEY=... python -m claimcheck.propose . --llm\n"
        "GEMINI_API_KEY=... python -m claimcheck.propose . --llm\n"
        "OPENAI_API_KEY=... python -m claimcheck.propose . --llm\n"
        "CLAIMCHECK_LLM_URL=http://localhost:11434/v1 CLAIMCHECK_LLM_MODEL=llama3.2 "
        "python -m claimcheck.propose . --llm"
        "</pre></details>"
        "</section>"
    )


def _post_helper_js(active_exp: str, api_token: str) -> str:
    """The script function `ccPost`, through which every button talks to the server.

    It sends JSON together with the token of the server and the name of the tutorial that the page shows.
    """
    return (
        f"const CC_TOKEN={json.dumps(api_token)},CC_EXP={json.dumps(active_exp)};"
        "function ccPost(path,body){"
        "return fetch(path+(CC_EXP?'?exp='+encodeURIComponent(CC_EXP):''),{method:'POST',"
        f"headers:{{'Content-Type':'application/json','{TOKEN_HEADER}':CC_TOKEN}},"
        "body:JSON.stringify(body)});}"
    )


#: The script behind the buttons of the page.
_BUTTONS_JS = (
    # A browser does not offer the clipboard to a page that comes from another computer over plain http. There the
    # text is copied out of a text box.
    "function ccCopy(text,label){"
    "const fb=document.getElementById('step-feedback');"
    "if(navigator.clipboard&&navigator.clipboard.writeText){"
    "navigator.clipboard.writeText(text).then(()=>{fb.textContent='Copied '+label+' to clipboard.';})"
    ".catch(()=>{fb.textContent='Select and copy '+label+' below.';});"
    "}else{const ta=document.createElement('textarea');ta.value=text;document.body.appendChild(ta);"
    "ta.select();try{document.execCommand('copy');fb.textContent='Copied '+label+' to clipboard.';}"
    "catch(_){fb.textContent='Select and copy '+label+' below.';}document.body.removeChild(ta);}}"
    # The buttons for the four steps, and those that copy a command.
    "document.getElementById('btn-step-1').addEventListener('click',()=>{"
    "ccCopy(document.getElementById('mcp-json-block').textContent,'MCP JSON config');"
    "document.getElementById('panel-step-1').scrollIntoView({behavior:'smooth'});});"
    "document.getElementById('btn-copy-claude').addEventListener('click',()=>{"
    "ccCopy(document.getElementById('claude-cmd-block').textContent,'Claude MCP command');});"
    # Only the server can connect Claude Code, because it has to run a command for that.
    "document.getElementById('btn-auto-mcp').addEventListener('click',async()=>{"
    "const fb=document.getElementById('step-feedback');"
    "if(!CC_TOKEN){fb.textContent='This page is a file, without a server. "
    "Run `python -m claimcheck.dashboard . --serve --open` to connect with one click.';return;}"
    "fb.textContent='Self-testing and registering claimcheck MCP server in Claude Code...';"
    "try{const res=await ccPost('/api/connect-mcp',{});const d=await res.json();"
    "fb.textContent=d.ok?('CONNECTED: '+d.claude+' (restart or reconnect Claude).')"
    ":('MCP setup failed: '+(d.error||'unknown error'));"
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
    "const el=document.getElementById('sec-claims')||document.getElementById('sec-empty')"
    "||document.getElementById('sec-mcp');"
    "el.scrollIntoView({behavior:'smooth'});"
    "document.getElementById('step-feedback').textContent='Showing adjudicated claims and figures.';});"
    "document.getElementById('btn-refresh').addEventListener('click',()=>{location.reload();});"
    # The question goes to the server, and the server asks the language model.
    "document.getElementById('cc-ask').addEventListener('click',async()=>{"
    "const st=document.getElementById('cc-status'),out=document.getElementById('cc-reply');"
    "const provider=document.getElementById('cc-provider').value;"
    "const url=document.getElementById('cc-url').value.trim();"
    "const model=document.getElementById('cc-model').value.trim();"
    "const key=document.getElementById('cc-key').value.trim();"
    "const q=document.getElementById('cc-prompt').value.trim();"
    "if(!CC_TOKEN){"
    "st.textContent='This page is a file, without a server.';"
    "out.textContent='Start the local dashboard server so /api/ask can call your LLM without CORS errors:"
    "\\n  python -m claimcheck.dashboard . --serve --open';return;}"
    "st.textContent='Sending request via local server ('+provider+')...';out.textContent='';"
    "try{const res=await ccPost('/api/ask',{provider,model,url,api_key:key,prompt:q});"
    "const data=await res.json();"
    "if(!res.ok||!data.ok){st.textContent='Error ('+provider+').';"
    "out.textContent=data.error||JSON.stringify(data,null,2);return;}"
    "st.textContent='Done ('+(data.by||provider)+').';out.textContent=data.reply||'';"
    "}catch(e){st.textContent='Request failed.';out.textContent=String(e);}});"
)

#: The script of the belief graph. The buttons above it dim every arrow that does not have the chosen status, a click
#: on a node shows what it is connected to, and a click on an arrow shows what that connection rests on.
_BELIEF_GRAPH_JS = (
    "(function(){const bp=document.getElementById('belief-graph-panel');if(!bp)return;"
    "const escH=(s)=>String(s||'').replace(/[&<>\"']/g,"
    "(c)=>({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;',\"'\":'&#39;'}[c]));"
    "const ins=document.getElementById('belief-inspector');"
    "const defIns=ins?ins.innerHTML:'';"
    "const edges=Array.from(bp.querySelectorAll('.belief-edge'));"
    "const nodes=Array.from(bp.querySelectorAll('.belief-node'));"
    "const fbar=document.getElementById('belief-filter-bar');"
    "const badgeCls=(st)=>st==='measured'||st==='published'?'v-agrees':"
    "(st==='falsified'?'v-refuted':'v-unverifiable');"
    "if(fbar){fbar.querySelectorAll('button[data-bst]').forEach((btn)=>{"
    "btn.addEventListener('click',()=>{"
    "fbar.querySelectorAll('button[data-bst]').forEach((b)=>b.setAttribute('aria-selected',String(b===btn)));"
    "const st=btn.dataset.bst||'all';const act=new Set();"
    "edges.forEach((e)=>{const es=e.dataset.status||'';"
    "const ok=(st==='all')||(st==='measured'&&(es==='measured'||es==='published'))"
    "||(st==='assumed'&&(es==='assumed'||es==='contested'))||(es===st);"
    "e.classList.toggle('belief-dim',!ok);"
    "if(ok){act.add(e.dataset.sub);act.add(e.dataset.obj);}});"
    "nodes.forEach((n)=>{n.classList.toggle('belief-dim',st!=='all'&&!act.has(n.dataset.nid));"
    "n.classList.remove('belief-sel');});"
    "if(ins&&st==='all')ins.innerHTML=defIns;});});}"
    "nodes.forEach((n)=>{n.addEventListener('click',()=>{"
    "const nid=n.dataset.nid||'';"
    "nodes.forEach((x)=>{x.classList.toggle('belief-sel',x===n);x.classList.remove('belief-dim');});"
    "const inc=edges.filter((e)=>e.dataset.sub===nid||e.dataset.obj===nid);"
    "const nbr=new Set([nid]);inc.forEach((e)=>{nbr.add(e.dataset.sub);nbr.add(e.dataset.obj);});"
    "edges.forEach((e)=>e.classList.toggle('belief-dim',e.dataset.sub!==nid&&e.dataset.obj!==nid));"
    "nodes.forEach((x)=>x.classList.toggle('belief-dim',inc.length>0&&!nbr.has(x.dataset.nid)));"
    "if(ins){let h='<div><strong>'+escH(nid)"
    "+'</strong> <span class=\"sub\">('+escH(n.dataset.kind)"
    "+', '+escH(n.dataset.status)+')</span>: '+escH(n.dataset.label)+'</div>';"
    "if(inc.length){h+='<ul style=\"margin:6px 0 0 18px;padding:0\">';"
    "inc.forEach((e)=>{const lnk=e.dataset.anchor?' <a href=\"#"
    "'+escH(e.dataset.anchor)+'\">[jump to '+escH(e.dataset.ref)+']</a>'"
    ":(e.dataset.ref?' ('+escH(e.dataset.ref)+')':'');"
    "h+='<li><span class=\"badge '+badgeCls(e.dataset.status)+'\">'+escH(e.dataset.status)"
    "+'</span> <code>'+escH(e.dataset.sub)+' --'+escH(e.dataset.pred)+'--&gt; "
    "'+escH(e.dataset.obj)+'</code>'+lnk"
    "+(e.dataset.ev||e.dataset.note?' &middot; '+escH(e.dataset.note||e.dataset.ev):'')+'</li>';});"
    "h+='</ul>';}ins.innerHTML=h;}});});"
    "edges.forEach((e)=>{e.addEventListener('click',()=>{"
    "edges.forEach((x)=>x.classList.toggle('belief-dim',x!==e));"
    "nodes.forEach((n)=>{n.classList.remove('belief-sel');"
    "n.classList.toggle('belief-dim',n.dataset.nid!==e.dataset.sub"
    "&&n.dataset.nid!==e.dataset.obj);});"
    "if(ins){const lnk=e.dataset.anchor?' &middot; <a href=\"#"
    "'+escH(e.dataset.anchor)+'\">Jump to adjudicated claim '+escH(e.dataset.ref)+'</a>'"
    ":(e.dataset.ref?' &middot; Tested by <code>'+escH(e.dataset.ref)+'</code>':'');"
    "ins.innerHTML='<div><span class=\"badge '+badgeCls(e.dataset.status)+'\">'+escH(e.dataset.status)"
    "+'</span> <code>'+escH(e.dataset.sub)+' --'+escH(e.dataset.pred)+'--&gt; "
    "'+escH(e.dataset.obj)+'</code>'+lnk+'</div>'"
    "+(e.dataset.ev?'<div style=\"margin-top:4px\">'+escH(e.dataset.ev)+'</div>':'')"
    "+(e.dataset.note?'<div class=\"sub\" style=\"margin-top:2px\">'+escH(e.dataset.note)+'</div>':'');}});});"
    "})();"
)

#: This script hides what is no longer new: once when the page is opened, because a saved page can be days old, and
#: then every 15 seconds.
_EXPIRY_JS = (
    "(function(){function sweep6h(){const nowS=Math.floor(Date.now()/1000);"
    "document.querySelectorAll('[data-expires]').forEach((el)=>{const ex=+(el.getAttribute('data-expires')||0);"
    "if(ex>0&&nowS>=ex)el.style.display='none';});"
    "const lst=document.getElementById('latest-6h-list'),cnt=document.getElementById('latest-6h-count');"
    "if(lst&&cnt){const rem=Array.from(lst.querySelectorAll('li')).filter((x)=>x.style.display!=='none').length;"
    "cnt.textContent=rem+' active item(s) \\u00b7 auto-expire after 6h';}}"
    "sweep6h();setInterval(sweep6h,15000);})();"
)


#: What a language model may do in the dice tutorial, for the section about MCP.
_DICE_PROCEDURES_HTML = (
    "<div id='panel-step-2' style='border-top:1px solid var(--line);padding-top:8px;margin-top:8px'>"
    "<div class='sub'><strong>"
    "Allowed experiment procedures &amp; self-healing MCP tools in this lab:</strong></div>"
    "<pre style='margin:6px 0 0;white-space:pre-wrap;font-size:12px;"
    "background:#030704;border:1px solid var(--line);padding:8px'>"
    "1) claimcheck_roll_dice(die_ids=['die_01','die_02','die_03'], "
    "n_sessions=10, rolls_per_session=10, surface='felt', "
    "out_csv='data/b1.csv', per_die_dir='data/per_die')\n"
    "   -> max 3 dice per call (die_01..die_10); surfaces: 'felt', 'glass', or 'both' "
    "(writes is_glass &amp; is_first_die columns for mean_diff / pool_check).\n"
    "2) claimcheck_get_dice_statistics(csv_path='data/b1.csv')  "
    "-> descriptive counts &amp; means only (not verdicts).\n"
    "3) claimcheck_get_schema() / claimcheck_get_context() / "
    "claimcheck_register_claim(toml_block='...') / claimcheck_remove_claim(...)\n"
    "   -> inspect exact TOML templates, upsert or delete claims/datasets cleanly, "
    "and validate with claimcheck_validate().\n"
    "4) claimcheck_run_snakemake(target='all') &amp; claimcheck_get_verdicts()  "
    "-> adjudicates claims, draws figures + CI diagrams, updates graph.ttl."
    "</pre></div>"
)


def _render_mcp_section(has_dice_lab: bool, *, shown_root: str, py_exe: str, saved: bool) -> str:
    """How to connect a language model over MCP, the protocol through which it can use the tools of claimcheck.

    There are settings to copy into most programs, and a command each for Claude Code and Antigravity. On the live page
    PYTHONPATH makes them find a claimcheck that is not installed. A saved page names no folder of this computer, and
    says which words to replace.
    """
    server: dict[str, Any] = {"command": py_exe, "args": ["-m", "claimcheck.mcp_server", shown_root]}
    mcp_run = shlex.join([server["command"], *server["args"]])
    claude_env = agy_env = to_replace = ""
    if not saved and (folder := checkout() or os.environ.get("PYTHONPATH")):
        server["env"] = {"PYTHONPATH": folder}
        path_env = shlex.quote(f"PYTHONPATH={folder}")
        claude_env, agy_env = f"--env {path_env} ", f"env {path_env} "
    if saved:
        to_replace = (
            f"<div class='sub'>Replace <code>{html.escape(shown_root)}</code> with the full path of the project "
            f"folder, and <code>{html.escape(py_exe)}</code> with the full path of the Python that has claimcheck."
            "</div>"
        )
    mcp_cfg = json.dumps({"mcpServers": {"claimcheck": server}}, indent=2)
    claude_cmd = f"claude mcp add -s local claimcheck {claude_env}-- {mcp_run}"
    agy_cmd = f"agy mcp add claimcheck -- {agy_env}{mcp_run}"
    dice_tools = " (roll_dice, get_dice_statistics)" if has_dice_lab else ""
    return (
        "<h2 id='sec-mcp'>Connect an AI assistant (optional)</h2>"
        "<section class='card'>"
        "<div style='display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:10px'>"
        "<button type='button' id='btn-step-1'>1. CONNECT YOUR LLM VIA MCP</button>"
        "<span>-&gt;</span>"
        f"<button type='button' id='btn-step-2'>2. ALLOWED PROCEDURES{dice_tools}</button>"
        "<span>-&gt;</span>"
        "<button type='button' id='btn-step-3'>3. REGISTER CLAIMS &amp; RUN SNAKEMAKE</button>"
        "<span>-&gt;</span>"
        "<button type='button' id='btn-step-4'>4. VIEW CLAIMS, FIGURES &amp; GRAPH</button>"
        "<button type='button' id='btn-refresh' style='margin-left:auto'>[REFRESH DASHBOARD]</button>"
        "</div>"
        "<div id='step-feedback' class='sub' style='margin-bottom:8px'>"
        "You do not need this to check claims. The buttons copy the settings for your assistant.</div>"
        f"<div id='panel-step-1'>{to_replace}"
        "<div class='sub'><strong>"
        "Claude Code (for this project only, run it in your terminal):</strong></div>"
        "<pre id='claude-cmd-block' style='margin:4px 0 8px;white-space:pre-wrap;font-size:12px;"
        "background:#030704;border:1px solid var(--line);padding:6px 8px'>"
        f"{html.escape(claude_cmd)}</pre>"
        "<div class='sub'><strong>Antigravity CLI (or paste JSON below into Claude Desktop / Cursor):</strong></div>"
        "<pre id='agy-cmd-block' style='margin:4px 0 8px;white-space:pre-wrap;font-size:12px;"
        "background:#030704;border:1px solid var(--line);padding:6px 8px'>"
        f"{html.escape(agy_cmd)}</pre>"
        "<pre id='mcp-json-block' style='margin:6px 0;white-space:pre-wrap;font-size:12px;"
        "background:#030704;border:1px solid var(--line);padding:8px'>"
        f"{html.escape(mcp_cfg)}</pre>"
        "<div style='display:flex;gap:8px;flex-wrap:wrap;margin-bottom:8px'>"
        "<button type='button' id='btn-auto-mcp'>[AUTO-CONNECT CLAUDE MCP]</button>"
        "<button type='button' id='btn-copy-claude'>[COPY CLAUDE MCP CMD]</button>"
        "<button type='button' id='btn-copy-agy'>[COPY AGY MCP CMD]</button>"
        "<button type='button' id='btn-copy-mcp'>[COPY MCP JSON]</button>"
        "</div>"
        "</div>" + (_DICE_PROCEDURES_HTML if has_dice_lab else "") + "</section>"
    )


#: What to do as long as there are no claims.
_FIRST_STEPS_HTML = (
    "<section class='card' id='sec-empty'><div class='nofig'>There are no checked claims yet. "
    "Write one in <code>context.toml</code>, run <code>python -m claimcheck.relate .</code> "
    "and build this page again. An AI assistant can do the same through the connection below.</div></section>"
)


#: The task of the dice tutorial.
_DICE_BRIEF_HTML = (
    "<h2>Investigation Brief (Question, Hypothesis, and Deliverable)</h2>"
    "<section class='card'>"
    "<dl class='kv'>"
    "<dt>Question</dt><dd>Among 10 six-sided dice "
    "(<code>die_01</code> to <code>die_10</code>) across two surfaces "
    "(<code>felt</code>, <code>glass</code>), which die or dice are unfair, "
    "under what condition, and by how much?</dd>"
    "<dt>Null hypothesis</dt><dd>"
    "Every die is fair on both surfaces (mean = 3.500, P(6) = 1/6, "
    "zero difference between surfaces or pairs of dice).</dd>"
    "<dt>Experiments</dt><dd>"
    "Only two procedures are allowed: <code>claimcheck_roll_dice</code> (at most 3 dice per call) "
    "and <code>claimcheck_get_dice_statistics</code> (descriptive summary). "
    "Register every claim in <code>context.toml</code> "
    "and run Snakemake via MCP so verdicts, figures, and <code>results/graph.ttl</code> appear here.</dd>"
    "<dt>Expected answer</dt><dd>"
    "Name which die or dice are unfair, state the bias magnitude with 95% CI and resampling unit, "
    "state any surface dependence, and include a known-answer claim and a fair-die control. Do not read "
    "<code>SEALED_ANSWER_KEY.md</code> or <code>model_answer/</code> until done.</dd>"
    "</dl></section>"
)


def _render_counts(claims: dict[str, Any], *, questions: list[dict[str, Any]], belief: dict[str, Any] | None) -> str:
    """The line of numbers under the title."""
    verdicts = claims.get("verdicts") or {}
    warnings = claims.get("warnings")
    n_answered = sum(1 for q in questions if q.get("answer"))
    spans = [
        f"<span>CLAIMS: {len(claims.get('relationships') or [])}</span>",
        f"<span class='v-agrees'>AGREES: {html.escape(str(verdicts.get('agrees', 0)))}</span>",
        f"<span class='v-refuted'>REFUTED: {html.escape(str(verdicts.get('refuted', 0)))}</span>",
        f"<span class='v-unverifiable'>UNVERIFIABLE: {html.escape(str(verdicts.get('unverifiable', 0)))}</span>",
        f"<span>SPEC ERRORS: {int(claims.get('n_spec_errors') or 0)}</span>",
    ]
    # Without a list of warnings in the file nobody has looked for any, and "0" would say that there are none.
    if warnings is not None:
        spans.append(f"<span class='{'v-unverifiable' if warnings else ''}'>WARNINGS: {len(warnings)}</span>")
    spans.append(f"<span>OPEN QUESTIONS: {len(questions) - n_answered}</span>")
    if n_answered:
        spans.append(f"<span class='v-agrees'>ANSWERED: {n_answered}</span>")
    if belief is not None:
        spans.append(
            "<span><a href='#sec-belief'>"
            f"BELIEF GRAPH: {len(belief.get('nodes') or [])}N / {len(belief.get('claims') or [])}E</a></span>"
        )
    # The fingerprints of relate.py and of context.toml that these verdicts come from.
    spans += [
        f"<span>RELATE: {html.escape(str(claims.get('relate_sha256', '-')))}</span>",
        f"<span>CONTEXT: {html.escape(str(claims.get('context_sha256', '-')))}</span>",
    ]
    return f"<div class='meta'>{''.join(spans)}</div>"


def render(
    root: Path | str,
    *,
    inline_figures: bool = True,
    active_exp: str = "",
    stages_path: Path | str | None = None,
    api_token: str = "",
) -> str:
    """Build the page about one project, as HTML.

    It shows the verdict on each claim with its picture and its numbers, the open questions, the belief graph, and how
    far the simulations are. The verdicts are those in `results/claims.json`: no claim is recomputed here.

    Parameters
    ----------
    root : Path or str
        The project folder.
    inline_figures : bool
        True makes one file that can be sent to others: the pictures are inside it, and it does not say where the
        project is on this computer, unless `stages.toml` has absolute paths. False is for the server, which hands out
        each picture at an address of its own.
    active_exp : str
        The name of the tutorial, if the request named one with `?exp=`. The page puts it into the addresses of its
        pictures and buttons.
    stages_path : Path or str, optional
        Another file about the simulations, see `load_stage_progress`.
    api_token : str
        The secret of the running server, which the buttons of the page have to send back. Only the server passes one:
        whoever gets a saved page could read it there.

    Raises
    ------
    FileNotFoundError
        If the project has no verdicts and no file about simulations either. The message says how to make the verdicts.
    ProjectError
        If the verdicts, the questions, the list of pictures or the stages are in a file that cannot be understood. The
        message names the file.
    """
    root = Path(root).resolve()
    sp = Path(stages_path).resolve() if stages_path is not None else None
    stage_doc = load_stage_progress(root, stages_path=sp)
    # While the simulations still run there may be no verdicts yet. The page then shows the stages and no claims.
    claims_path = root / "results" / "claims.json"
    if claims_path.is_file():
        claims = _read_json(claims_path)
    elif stage_doc is not None:
        claims = {"project": stage_doc.get("title") or root.name, "verdicts": {}, "relationships": []}
    else:
        raise no_verdicts(root)
    fig_index = _figure_index(root)
    belief, belief_error = _resolve_belief_graph(root, claims)
    questions = _project_questions(root)

    # The claims with their warnings, the questions, and the two graphs.
    project = html.escape(str(claims.get("project", root.name)))
    rels = claims.get("relationships") or []
    warnings: list[dict[str, Any]] = claims.get("warnings") or []
    warnings_section = _render_other_warnings(rels, warnings)
    claims_table, claim_cards, claim_anchors = _render_claims(
        root, rels, fig_index=fig_index, warnings=warnings, inline_figures=inline_figures, active_exp=active_exp
    )
    questions_section = _render_questions_section(questions)
    belief_section = _render_belief_section(belief, claim_anchors) if belief is not None else ""
    graph_section = _render_graph_section(root)

    # The commands on the page name the project and claimcheck. A saved page may be published, so there they name no
    # place on this computer.
    if inline_figures:
        shown_root, serve_root, py_exe = root.name, ".", "python"
    else:
        shown_root = serve_root = str(root)
        py_exe = sys.executable or "python"
    serve_cmd = shlex.join([py_exe, "-m", "claimcheck.dashboard", serve_root, "--serve", "--open"])
    llm_section = _render_llm_section(_default_provider(api_token), serve_cmd=serve_cmd)
    script = _post_helper_js(active_exp, api_token) + _BUTTONS_JS + _BELIEF_GRAPH_JS + _EXPIRY_JS

    # How the grading works is explained in the dice tutorial, and on any page that has no claims yet. How to connect a
    # language model is at the end of every page, because nobody needs that to read the claims.
    has_dice_lab = (root / "dice_lab.py").is_file()
    in_dice_tutorial = has_dice_lab or (root.parent / "dice_lab.py").is_file()
    how_section = _render_how_it_works_panel(in_dice_tutorial) if (in_dice_tutorial or not rels) else ""
    mcp_section = _render_mcp_section(has_dice_lab, shown_root=shown_root, py_exe=py_exe, saved=inline_figures)

    stage_section = _render_stage_progress_section(stage_doc)
    sim_results_section = _render_sim_results_section(
        root, stage_doc, inline_figures=inline_figures, active_exp=active_exp
    )
    tut_nav = _render_tutorial_nav(root, http_mode=not inline_figures)

    # The name of this computer and its graphics cards are for the live page only.
    gpu_line = "" if inline_figures else f"<div class='sub'>{html.escape(_local_gpu_status())}</div>"
    belief_banner = ""
    if belief_error:
        belief_banner = (
            "<div class='banner-live' id='sec-belief-error'>THE [belief] TABLE IN context.toml DID NOT LOAD: "
            f"{html.escape(belief_error)}</div>"
        )
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>claimcheck :: {project}</title>"
        f"<style>{_CSS}</style></head><body><div class='wrap'>"
        + tut_nav
        + f"<h1>claimcheck :: {project}</h1>"
        + f"<div class='sub'>Directory: {html.escape(shown_root)}</div>"
        + gpu_line
        + _render_counts(claims, questions=questions, belief=belief)
        + belief_banner
        + stage_section
        + sim_results_section
        + how_section
        + (_DICE_BRIEF_HTML if has_dice_lab else "")
        + (_FIRST_STEPS_HTML if not rels else "")
        + claims_table
        + warnings_section
        + belief_section
        + claim_cards
        + questions_section
        + graph_section
        + llm_section
        + mcp_section
        + f"<script>{script}</script>"
        + "</div></body></html>\n"
    )


def build(
    root: Path | str,
    output: Path | str | None = None,
    *,
    stages_path: Path | str | None = None,
) -> Path:
    """Write the page about one project to a file that carries everything it needs.

    Parameters
    ----------
    root : Path or str
        The project folder.
    output : Path or str, optional
        Where the page goes. `results/dashboard.html` in the project if it is left out.
    stages_path : Path or str, optional
        Another file about the simulations, see `load_stage_progress`.

    Returns
    -------
    Path
        The file that was written.
    """
    root = Path(root).resolve()
    out = Path(output) if output is not None else root / "results" / "dashboard.html"
    return atomic_write_text(
        out,
        render(root, inline_figures=True, stages_path=stages_path),
        encoding="utf-8",
    )


def discover_experiments(roots: Sequence[Path | str]) -> list[Path]:
    """Find the projects that have verdicts.

    Parameters
    ----------
    roots : sequence of Path or str
        Project folders, or folders to search for projects. One that is a project itself is not searched for more.

    Returns
    -------
    list of Path
        Each project once, in the order of `roots`, and sorted by path within each of them.
    """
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
                # Snakemake keeps working copies in a folder of its own. They are no projects.
                if ".snakemake" in claims_file.parts:
                    continue
                exp_dir = claims_file.parent.parent.resolve()
                if exp_dir not in seen:
                    seen.add(exp_dir)
                    found.append(exp_dir)
    return found


def _project_title(exp_dir: Path) -> str:
    """The title of a project in context.toml, or an empty text if there is none or the file cannot be read."""
    try:
        context = tomllib.loads((exp_dir / "context.toml").read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return ""
    return str((context.get("project") or {}).get("title") or "")


def _render_index_claim(r: dict[str, Any], anchor: str, *, page_name: str, project: str) -> str:
    """One claim as a row of the index, with a link to the page of the project and one to its card there."""
    cid = str(r.get("id") or f"{r.get('x', '?')} ~ {r.get('y', '?')}")
    verdict = str(r.get("verdict") or "unverifiable")
    # A control gets a neutral colour, whatever its verdict is.
    if _CONTROL_RE.search(cid):
        badge_class = "v-ctl"
    else:
        badge_class = {"agrees": "v-agrees", "refuted": "v-refuted"}.get(verdict, "v-unverifiable")
    est, lo, hi = r.get("estimate"), r.get("ci_lo"), r.get("ci_hi")
    est_text = f"{est:.4g}" if isinstance(est, int | float) and math.isfinite(est) else "null"
    has_ci = all(isinstance(bound, int | float) and math.isfinite(bound) for bound in (lo, hi))
    ci_text = f"[{lo:.4g}, {hi:.4g}]" if has_ci else "no CI"
    return (
        "<tr>"
        f"<td><a href='{html.escape(page_name)}' style='color:var(--mut)'>{html.escape(project)}</a></td>"
        f"<td><a href='{html.escape(page_name)}#{html.escape(anchor)}' "
        f"style='color:var(--accent)'><code>{html.escape(cid)}</code></a></td>"
        f"<td><code>{html.escape(str(r.get('method') or ''))}</code></td>"
        f"<td>{est_text} {ci_text}</td>"
        f"<td><span class='badge {badge_class}'>{html.escape(verdict.upper())}</span></td>"
        "</tr>"
    )


def _render_index_project(exp_dir: Path, page_name: str) -> tuple[dict[str, int], str, list[str]]:
    """One project in the index: its numbers, its row in the first table, and the rows of its claims in the second."""
    claims_doc = _read_json(exp_dir / "results" / "claims.json")
    title = _project_title(exp_dir)
    rels = claims_doc.get("relationships") or []
    verdicts = [r.get("verdict") for r in rels]
    n_agrees = verdicts.count("agrees")
    n_refuted = verdicts.count("refuted")
    n_unverifiable = verdicts.count("unverifiable")
    has_graph = (exp_dir / "results" / "graph.ttl").is_file()
    n_open = sum(1 for q in _project_questions(exp_dir) if not q.get("answer"))

    project = str(claims_doc.get("project") or exp_dir.name)
    graph_badge = (
        "<span class='badge v-agrees'>IN CORPUS</span>"
        if has_graph
        else "<span class='badge v-unverifiable'>NO GRAPH</span>"
    )
    row = (
        "<tr>"
        f"<td><a href='{html.escape(page_name)}' style='color:var(--accent);font-weight:700'>"
        f"{html.escape(project)}</a>"
        + (f"<div class='sub'>{html.escape(title)}</div>" if title else "")
        + f"<div class='sub'><code>{html.escape(exp_dir.name)}</code></div></td>"
        f"<td>{len(rels)}</td>"
        f"<td><span class='badge v-agrees'>{n_agrees} HOLDS</span></td>"
        f"<td><span class='badge {'v-refuted' if n_refuted else 'v-ctl'}'>{n_refuted} REFUTED</span></td>"
        f"<td><span class='badge {'v-unverifiable' if n_unverifiable else 'v-ctl'}'>"
        f"{n_unverifiable} UNVERIFIABLE</span></td>"
        f"<td>{graph_badge}</td>"
        f"<td>{n_open}</td>"
        "</tr>"
    )
    numbers = {
        "claims": len(rels),
        "agrees": n_agrees,
        "refuted": n_refuted,
        "unverifiable": n_unverifiable,
        "graphs": int(has_graph),
        "questions": n_open,
    }
    claim_rows = [
        _render_index_claim(r, anchor, page_name=page_name, project=project)
        for r, anchor in zip(rels, _claim_anchors(rels), strict=True)
    ]
    return numbers, row, claim_rows


def build_multi(
    roots: Sequence[Path | str],
    out_dir: Path | str,
    *,
    title: str = "Claimcheck Campaign Dashboard",
) -> Path:
    """Write a page for each of several projects, and an index of them all.

    Parameters
    ----------
    roots : sequence of Path or str
        Project folders, or folders to search for projects, as in `discover_experiments`.
    out_dir : Path or str
        The folder for the pages. It is made if it does not exist.
    title : str
        The heading of the index.

    Returns
    -------
    Path
        The index, `index.html` in `out_dir`.

    Raises
    ------
    FileNotFoundError
        If no project with verdicts is found.
    """
    exps = discover_experiments(roots)
    if not exps:
        raise FileNotFoundError("No adjudicated experiment directories containing results/claims.json were found.")
    site_dir = Path(out_dir).resolve()
    site_dir.mkdir(parents=True, exist_ok=True)

    # A page for each project, and what the index says about it.
    page_names = {"index"}
    numbers: list[dict[str, int]] = []
    project_rows: list[str] = []
    claim_rows: list[str] = []
    for exp_dir in exps:
        folder = re.sub(r"[^A-Za-z0-9_-]+", "_", exp_dir.name).strip("_") or "experiment"
        name = _unique_name(folder, page_names)
        build(exp_dir, site_dir / f"{name}.html")
        project_numbers, row, rows = _render_index_project(exp_dir, f"{name}.html")
        numbers.append(project_numbers)
        project_rows.append(row)
        claim_rows += rows

    total = {key: sum(n[key] for n in numbers) for key in numbers[0]}
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%SZ")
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
        f"<span>CLAIMS: {total['claims']}</span>"
        f"<span style='color:var(--ok)'>HOLDS: {total['agrees']}</span>"
        f"<span style='color:var(--bad)'>REFUTED: {total['refuted']}</span>"
        f"<span style='color:var(--unv)'>UNVERIFIABLE: {total['unverifiable']}</span>"
        f"<span>IN CORPUS: {total['graphs']}/{len(exps)}</span>"
        f"<span>OPEN QUESTIONS: {total['questions']}</span>"
        "</div>"
        "<h2>Experiments</h2>"
        "<section class='card'><table><thead><tr>"
        "<th>Experiment</th><th>Claims</th><th>Holds</th><th>Refuted</th>"
        "<th>Unverifiable</th><th>Ontology Graph</th><th>Open Questions</th>"
        f"</tr></thead><tbody>{''.join(project_rows)}</tbody></table></section>"
        "<h2>All Adjudicated Claims</h2>"
        "<section class='card'><table><thead><tr>"
        "<th>Experiment</th><th>Claim ID</th><th>Estimator</th>"
        "<th>Estimate [95% CI]</th><th>Verdict</th>"
        f"</tr></thead><tbody>{''.join(claim_rows)}</tbody></table></section>"
        "</div></body></html>\n"
    )
    return atomic_write_text(site_dir / "index.html", index_html, encoding="utf-8")


def launch_browser(target: str) -> bool:
    """Open an address in the browser of this computer.

    Parameters
    ----------
    target : str
        The address, starting with `http://` or `file://`.

    Returns
    -------
    bool
        False if there is no screen, or no program that opens addresses.
    """
    # On Linux, Python's `webbrowser` hands the output of this program on to the browser. Whoever reads that output to
    # its end, such as a test or an MCP client, then waits until the browser is closed. So here it starts on its own.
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
    """Open a saved page in the browser of this computer. False if that is not possible."""
    return launch_browser(Path(path).resolve().as_uri())


def _dashboard_state(exp_root: Path) -> dict[str, Any]:
    """What a language model gets to know about a project: how each claim came out, and the open questions."""
    claims_path = exp_root / "results" / "claims.json"
    claims = _read_json(claims_path) if claims_path.is_file() else {}
    rels = claims.get("relationships") or []
    open_only = [q for q in _project_questions(exp_root) if not q.get("answer")]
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
            {"id": q.get("id"), "kind": q.get("kind"), "question": q.get("question")} for q in open_only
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
    """Ask a language model about the project. Returns its answer and which model gave it.

    The server does this for the page. A browser does not let a page read answers from another address unless that
    address allows it, and a page cannot run the `claude` command.
    """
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
            raise RuntimeError(
                "`claude` CLI not found on PATH. Choose Anthropic/OpenAI/Gemini/Ollama or install Claude Code."
            )
        cmd = [exe, "-p"]
        if url:
            raise RuntimeError("Claude Code takes no endpoint URL. Empty that box, or pick another provider")
        # The command would take a name that starts with a dash for an option.
        if model.startswith("-"):
            raise RuntimeError(f"{model!r} is not a model name")
        if model:
            cmd.extend(["--model", model])
        # Claude Code takes a key from the environment before the login of the user. The login should count, unless
        # somebody typed a key into the form, so the keys in the environment are left out.
        cli_env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
        api_key = api_key.strip()
        if api_key:
            cli_env["ANTHROPIC_API_KEY"] = api_key
        r = subprocess.run(
            cmd, input=full_prompt, capture_output=True, text=True, cwd=str(exp_root), env=cli_env, timeout=120
        )
        if r.returncode != 0:
            # The message goes to the page, so the key must not be in it. Of a long one, the end is enough.
            err = "\n".join(p.strip() for p in (r.stdout, r.stderr) if p and p.strip())
            err = _propose._without_secrets(err, api_key)[-600:]
            raise RuntimeError(f"claude CLI exited with status {r.returncode}: {err}")
        return (r.stdout or "").strip(), f"claude-cli:{model or 'default'}"

    # The address was typed into the page. `url_from_page` makes sure that no key from the environment is sent there.
    return _propose.ask_model(full_prompt, provider=prov, model=model, url=url, api_key=api_key, url_from_page=True)


def _snakemake_is_running(root: Path) -> bool:
    """Whether Snakemake is running in this project. It keeps lock files there for as long as it does."""
    return any((root / ".snakemake" / "locks").glob("*"))


#: A run that was killed leaves its lock behind, and then the page waits for a run that never ends.
_STALE_LOCK = "If no run is in progress, one was killed: <code>snakemake --unlock</code> removes its lock."


def _inject_pipeline_banner(cached_html: str) -> str:
    """The last page that could be built, marked as old while Snakemake runs. It loads itself again every 2 s."""
    meta = "<meta http-equiv='refresh' content='2'>"
    banner = (
        "<div class='banner-live'>PIPELINE RUNNING \u2014 auto-refreshing in 2s... "
        f"(showing last completed snapshot) {_STALE_LOCK}</div>"
    )
    out = cached_html.replace("<head>", f"<head>{meta}", 1)
    if "<div class='wrap'>" in out:
        out = out.replace("<div class='wrap'>", f"<div class='wrap'>{banner}", 1)
    else:
        out = banner + out
    return out


def _pipeline_running_page(project_name: str) -> str:
    """The page while Snakemake runs and there is no earlier page to show. It loads itself again every 2 s."""
    esc = html.escape(project_name)
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta http-equiv='refresh' content='2'>"
        f"<title>claimcheck :: {esc} (running)</title>"
        f"<style>{_CSS}</style></head><body><div class='wrap'>"
        f"<h1>claimcheck :: {esc}</h1>"
        "<div class='banner-live'>PIPELINE RUNNING \u2014 Adjudicating claims \u2014 auto-refreshing in 2s...</div>"
        "<section class='card'><div class='sub'>Snakemake is currently recomputing verdicts and figures. "
        "This page will reload automatically when <code>results/claims.json</code> is ready. "
        f"{_STALE_LOCK}</div></section>"
        "</div></body></html>\n"
    )


def _error_page(message: str) -> str:
    """The page for an error that has no page of its own."""
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>claimcheck :: server error</title><style>{_CSS}</style></head>"
        "<body><div class='wrap'><h1>claimcheck :: 500 internal error</h1>"
        "<section class='card'><pre style='margin:0;white-space:pre-wrap;color:var(--bad)'>"
        f"{html.escape(message)}</pre></section></div></body></html>\n"
    )


def _render_unbuilt_tutorial(target_root: Path, active_exp: str, reason: str, api_token: str) -> str:
    """The page of a project that has no results to show: the reason, and a button that makes them."""
    nav = _render_tutorial_nav(target_root, http_mode=True)
    name = html.escape(target_root.name)
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>claimcheck :: {name} (no results)</title>"
        f"<style>{_CSS}</style></head><body><div class='wrap'>" + nav + f"<h1>claimcheck :: {name}</h1>"
        f"<div class='sub'>Directory: {html.escape(str(target_root))}</div>"
        "<section class='card'>"
        f"<div class='nofig' style='margin-bottom:12px'>{html.escape(reason)}<br>"
        "Click below to execute <code>snakemake -c1 all</code> "
        "and render all claims, figures, and provenance artifacts. "
        "Delete a broken result first: Snakemake does not remake one that is in place.</div>"
        "<button type='button' id='btn-init-build'>[BUILD &amp; RUN SNAKEMAKE NOW]</button> "
        "<span id='init-status' class='sub' style='margin-left:8px'></span>"
        "<pre id='init-log' style='margin-top:10px;white-space:pre-wrap;font-size:12px;"
        "background:#030704;border:1px solid var(--line);padding:8px;display:none'></pre>"
        "</section>"
        f"<script>{_post_helper_js(active_exp, api_token)}"
        "document.getElementById('btn-init-build').addEventListener('click',async(ev)=>{"
        "const btn=ev.target,st=document.getElementById('init-status'),lg=document.getElementById('init-log');"
        "btn.disabled=true;st.textContent='Running Snakemake (may take 10-35s)...';"
        "lg.style.display='block';lg.textContent='Building workflow...';"
        "try{const res=await ccPost('/api/run-snakemake',{target:'all'});"
        "const d=await res.json();"
        "if(!res.ok||!d.ok){st.textContent='Build failed.';lg.textContent=d.error||'error';btn.disabled=false;return;}"
        "st.textContent='Build complete! Loading dashboard...';"
        "lg.textContent=d.result.tail||'OK';setTimeout(()=>location.reload(),400);"
        "}catch(e){st.textContent='Failed.';lg.textContent=String(e);btn.disabled=false;}});"
        "</script></div></body></html>\n"
    )


def _resolve_active_exp(default_root: Path, query: str) -> tuple[Path, str]:
    """The project that a request means, and the name of the tutorial if it asks for one with `?exp=`.

    Only the tutorials beside the project that is served can be asked for, so nobody can name another folder.
    """
    qs = urllib.parse.parse_qs(query)
    exp_slug = (qs.get("exp") or [""])[0].strip()
    if not exp_slug:
        return default_root, ""
    allowed = {slug: path for slug, _, path, _ in discover_tutorials(default_root)}
    if exp_slug not in allowed:
        raise KeyError(f"unknown tutorial {exp_slug!r}")
    return allowed[exp_slug], exp_slug


#: The header in which the pages send the token back. A browser lets a page of another site send such a header only if
#: the server allows it (CORS), and this one never does.
TOKEN_HEADER = "X-Claimcheck-Token"

#: The largest request that is read (1 MiB), and for how many seconds the server waits for the next piece of one.
MAX_POST_BYTES = 1024 * 1024
MAX_BODY_SECONDS = 15.0

#: To listen here means to listen on every network connection of this computer.
_WILDCARD_HOSTS = ("", "0.0.0.0")
#: The names that lead a computer back to itself, whichever computer it is.
_LOOPBACK = re.compile(r"localhost|127(\.\d{1,3}){3}|\[::1\]", re.I)


class _Refused(Exception):
    """A request that the server turns down, with the HTTP status and the reason to send back."""

    def __init__(self, status: int, reason: str) -> None:
        super().__init__(reason)
        self.status = status


def host_name(value: str) -> str:
    """Take the name out of a `Host` header or an `--allow-host` option, in lower case and without the port.

    Raises
    ------
    ValueError
        If the text is not a host name.

    Examples
    --------
    >>> host_name("Lab-PC.example.org:8765")
    'lab-pc.example.org'
    """
    m = re.fullmatch(r"(\[[0-9a-f:.]+\]|[a-z0-9._-]+?)\.?(:\d{1,5})?", value.strip().lower())
    if m is None:
        raise ValueError(f"{value!r} is not a host name")
    return m.group(1)


class _DashboardHandler(http.server.BaseHTTPRequestHandler):
    """Answers one request: GET asks for the page and its pictures, POST comes from a button."""

    server: _DashboardServer

    def _check_host(self) -> None:
        """Turn the request down unless it asks for this server by one of its names.

        Another site can let its own name lead to this address. The browser would then let that site read the page and
        the token in it. This is known as DNS rebinding.
        """
        try:
            name = host_name(", ".join(self.headers.get_all("Host") or []))
        except ValueError:
            raise _Refused(403, "the request must name one host") from None
        if name not in self.server.names and not _LOOPBACK.fullmatch(name):
            raise _Refused(
                403,
                f"this dashboard does not answer to the name {name}. If it is a name of this "
                f"computer, restart the server with --allow-host {name}",
            )

    def _read_request(self) -> dict[str, Any]:
        """The data of a POST, if it comes from a page of this server. Otherwise the request is turned down.

        The body is read before the checks that can fail for another site. A server that hangs up without reading it
        breaks the connection, and then the browser shows that instead of the reason.
        """
        # First the size, so that nobody can fill the memory or keep the server waiting forever.
        length = self.headers.get("Content-Length") or ""
        if not re.fullmatch(r"[0-9]{1,18}", length):
            raise _Refused(400, "the request must give the length of its body")
        if int(length) > MAX_POST_BYTES:
            raise _Refused(413, f"the body is larger than {MAX_POST_BYTES} bytes")
        self.connection.settimeout(MAX_BODY_SECONDS)
        try:
            body = self.rfile.read(int(length))
        except TimeoutError:
            raise _Refused(408, "the body did not arrive") from None
        # Then who asks. The comparison takes as long for an almost right token as for any other of its length, so the
        # time does not help to guess it.
        self._check_host()
        token = self.headers.get(TOKEN_HEADER) or ""
        if not secrets.compare_digest(token.encode(), self.server.api_token.encode()):
            raise _Refused(403, "the page's token is missing or old. Reload the page: the server was restarted")
        # Then whether it is what `ccPost` sends: a JSON object.
        if self.headers.get_content_type() != "application/json":
            raise _Refused(415, "the body must be sent as application/json")
        try:
            doc = json.loads(body)
        except (ValueError, RecursionError) as exc:
            raise _Refused(400, f"the body is not valid JSON: {exc}") from None
        if not isinstance(doc, dict):
            raise _Refused(400, "the body must be a JSON object")
        return doc

    def end_headers(self) -> None:
        """Add two rules for the browser to every answer.

        No other site may show this page inside its own, where a click meant for that site could press a button here.
        And the browser takes a file for what the server says it is, and does not guess.
        """
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        *,
        extra_headers: dict[str, str] | None = None,
        allow_gzip: bool = False,
    ) -> None:
        """Send a complete answer. With `allow_gzip` it is compressed if the browser can unpack it."""
        headers_out = dict(extra_headers or {})
        if allow_gzip:
            headers_out["Vary"] = "Accept-Encoding"
            if "gzip" in self.headers.get("Accept-Encoding", "").lower():
                body = gzip.compress(body, compresslevel=6)
                headers_out["Content-Encoding"] = "gzip"
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for name, value in headers_out.items():
            self.send_header(name, value)
        self.end_headers()
        # It is no error if the browser has gone away in the meantime.
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            self.wfile.write(body)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        """Send an answer for a script on the page, or for another program."""
        self._send_bytes(status, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")

    def _send_page(self, page: str) -> None:
        """Send a page. The browser is told not to store it, because the token is in it."""
        self._send_bytes(
            200,
            page.encode("utf-8"),
            "text/html; charset=utf-8",
            extra_headers={"Cache-Control": "no-store"},
            allow_gzip=True,
        )

    def _send_not_found(self) -> None:
        """Say that there is nothing at this address."""
        self._send_bytes(404, b"Not found\n", "text/plain; charset=utf-8")

    def _send_figure(self, raw_name: str, folder: Path) -> None:
        """Send one PNG that lies directly in `folder`.

        The name comes from the request, so it could try to lead somewhere else. It may not contain a path, and a link
        is followed before the folder is compared.
        """
        name = urllib.parse.unquote(raw_name)
        if not name or "/" in name or "\\" in name or name in (".", ".."):
            self._send_not_found()
            return
        png = (folder / name).resolve()
        if png.parent != folder or png.suffix.lower() != ".png" or not png.is_file():
            self._send_not_found()
            return
        # The browser may keep the picture for an hour. When it asks again with the mark (ETag) it got the first time
        # and the file is still the same, the answer is 304, "not changed", without the picture.
        st = png.stat()
        etag = f'"{st.st_mtime_ns:x}-{st.st_size:x}"'
        headers = {"ETag": etag, "Cache-Control": "public, max-age=3600"}
        known = [tag.strip() for tag in self.headers.get("If-None-Match", "").split(",")]
        if etag in known or "*" in known:
            self.send_response(304)
            for header, value in headers.items():
                self.send_header(header, value)
            self.end_headers()
            return
        self._send_bytes(200, png.read_bytes(), "image/png", extra_headers=headers)

    def _send_sim_figure(self, route: str, target_root: Path, stages: Path | None) -> None:
        """Send a picture of a simulation. It is asked for by its key, and only a picture on the page has one."""
        stage_doc = load_stage_progress(target_root, stages_path=stages)
        for item in _discover_sim_figures(target_root, stage_doc):
            if route == f"/figures/sim/{item['key']}.png":
                self._send_figure(urllib.parse.quote(item["png_path"].name), item["png_path"].parent)
                return
        self._send_not_found()

    def _send_status(self, target_root: Path) -> None:
        """Send a status for other programs: the number of verdicts, their date, and whether Snakemake is running."""
        claims_path = target_root / "results" / "claims.json"
        mtime_ns, n_claims = None, 0
        with contextlib.suppress(OSError, ProjectError):
            n_claims = len(_read_json(claims_path).get("relationships") or [])
            mtime_ns = claims_path.stat().st_mtime_ns
        self._send_json(
            200,
            {
                "ok": True,
                "claims_mtime_ns": mtime_ns,
                "n_claims": n_claims,
                "pipeline_running": _snakemake_is_running(target_root),
            },
        )

    def _live_page(self, target_root: Path, slug: str, stages: Path | None) -> str:
        """The page about a project, built from its files as they are now.

        A file can be missing or cut off. While Snakemake runs that is normal, and the page waits for it. Otherwise the
        page says what is wrong and offers to build the results.
        """
        server = self.server
        with server.last_pages_lock:
            last_page = server.last_pages.get(slug)
        try:
            # Another tutorial without verdicts gets the page with the build button. If it has a file about its
            # stages, `render` would make a page without that button.
            if target_root != server.exp_root and not (target_root / "results" / "claims.json").is_file():
                raise no_verdicts(target_root)
            page = render(
                target_root,
                inline_figures=False,
                active_exp=slug,
                stages_path=stages,
                api_token=server.api_token,
            )
        except (OSError, ProjectError) as exc:
            if not _snakemake_is_running(target_root):
                return _render_unbuilt_tutorial(target_root, slug, str(exc), server.api_token)
            if last_page is None:
                return _pipeline_running_page(target_root.name)
            return _inject_pipeline_banner(last_page)
        with server.last_pages_lock:
            server.last_pages[slug] = page
        return page

    def do_GET(self) -> None:
        """Answer a GET: the page, one of its pictures, or a short status for other programs."""
        try:
            self._check_host()
            parsed = urllib.parse.urlsplit(self.path)
            route = parsed.path
            # Browsers ask for an icon on their own. There is none.
            if route == "/favicon.ico":
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.send_header("Cache-Control", "public, max-age=86400")
                self.end_headers()
                return
            try:
                target_root, slug = _resolve_active_exp(self.server.exp_root, parsed.query)
            except KeyError as exc:
                self._send_json(404, {"ok": False, "error": str(exc)})
                return
            # `stages_path` belongs to the project that is served. Another tutorial has its own file.
            stages = self.server.stages_path if target_root == self.server.exp_root else None
            if route == "/api/status":
                self._send_status(target_root)
            elif route.startswith("/figures/claims/"):
                folder = (target_root / "figures" / "claims").resolve()
                self._send_figure(route.removeprefix("/figures/claims/"), folder)
            elif route.startswith("/figures/sim/"):
                self._send_sim_figure(route, target_root, stages)
            elif route in ("", "/", "/index.html", "/dashboard.html"):
                self._send_page(self._live_page(target_root, slug, stages))
            else:
                self._send_not_found()
        except _Refused as exc:
            self.log_error("refused GET %r: %s", self.path, exc)
            self._send_bytes(exc.status, f"{exc}\n".encode(), "text/plain; charset=utf-8")
        except Exception as exc:
            # Whatever else goes wrong ends on a page that says so, and the server goes on.
            self.log_error("GET %s failed: %s", self.path, exc)
            self._send_bytes(500, _error_page(str(exc)).encode("utf-8"), "text/html; charset=utf-8")

    def _connect_mcp(self, target_root: Path) -> None:
        """Connect Claude Code to the MCP server of this project."""
        try:
            from claimcheck import mcp_server as _mcp

            self._send_json(200, _mcp.connect_claude_mcp(target_root))
        except Exception as exc:
            self.log_error("POST /api/connect-mcp failed: %s", exc)
            self._send_json(502, {"ok": False, "error": str(exc)})

    def _run_snakemake(self, target_root: Path, req: dict[str, Any]) -> None:
        """Build the results, or one target of them.

        The tool that does it turns anything into text, so a wrong type has to be caught here. It also takes a `root`,
        which would run another project, so nothing but the target is passed on.
        """
        try:
            from claimcheck import mcp_server as _mcp

            target = req.get("target", "all")
            if not isinstance(target, str):
                raise ValueError(f"target must be a rule or file name, not {target!r}")
            res = _mcp.call_tool(target_root, "claimcheck_run_snakemake", {"target": target})
            self._send_json(200, {"ok": True, "result": res})
        except Exception as exc:
            self.log_error("POST /api/run-snakemake failed: %s", exc)
            self._send_json(400, {"ok": False, "error": str(exc)})

    def _ask(self, target_root: Path, req: dict[str, Any]) -> None:
        """Send the question from the form to a language model, and its answer back to the page."""
        try:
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
        except Exception as exc:
            self.log_error("POST /api/ask failed: %s", exc)
            self._send_json(502, {"ok": False, "error": str(exc)})

    def do_POST(self) -> None:
        """Do what a button asks for: connect Claude Code, run Snakemake, or ask a language model."""
        try:
            req = self._read_request()
        except _Refused as exc:
            self.log_error("refused POST %r: %s", self.path, exc)
            self._send_json(exc.status, {"ok": False, "error": str(exc)})
            return
        parsed = urllib.parse.urlsplit(self.path)
        route = parsed.path.rstrip("/")
        try:
            target_root, _ = _resolve_active_exp(self.server.exp_root, parsed.query)
        except KeyError as exc:
            self._send_json(404, {"ok": False, "error": str(exc)})
            return
        if route == "/api/connect-mcp":
            self._connect_mcp(target_root)
        elif route == "/api/run-snakemake":
            self._run_snakemake(target_root, req)
        elif route == "/api/ask":
            self._ask(target_root, req)
        else:
            self._send_json(404, {"ok": False, "error": f"unknown endpoint {self.path}"})

    def log_message(self, format: str, *args: object) -> None:
        """Write nothing about a request that went well. By default each one gets a line in the terminal."""

    def log_error(self, format: str, *args: object) -> None:
        """Write to the terminal what went wrong with a request."""
        msg = format % args if args else format
        sys.stderr.write(f"[claimcheck.dashboard] ERROR {msg}\n")


class _DashboardServer(http.server.ThreadingHTTPServer):
    """The server, with a thread for each request, and what the requests have in common."""

    # How many connections may wait until they are served. A page can have many pictures, and Python's 5 are few.
    request_queue_size = 128
    # The same port can be used again right after a restart, and Ctrl+C does not wait for a request to finish.
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address: tuple[str, int], *, exp_root: Path, names: set[str], stages_path: Path | None) -> None:
        self.exp_root = exp_root
        self.names = names
        self.stages_path = stages_path
        self.api_token = secrets.token_urlsafe(32)
        # The last good page of each project, to show while Snakemake writes new results. Requests are answered side
        # by side, so only one at a time may touch it.
        self.last_pages: dict[str, str] = {}
        self.last_pages_lock = threading.Lock()
        super().__init__(address, _DashboardHandler)


def create_server(
    root: Path | str,
    port: int = 8765,
    host: str = "127.0.0.1",
    *,
    allow_hosts: Sequence[str] = (),
    stages_path: Path | None = None,
) -> http.server.ThreadingHTTPServer:
    """Set up the server for the live page of a project.

    The page is built again each time it is loaded, so it shows the newest results. A web site that is open in the same
    browser cannot use the server: it answers only if it is asked by one of its own names, and its buttons work only
    with a token that its own pages hold. There is no login, so whoever can reach the server can use it.

    Parameters
    ----------
    root : Path or str
        The project folder.
    port : int
        With 0 the system picks a free one. `server_address` of the result says which.
    host : str
        The address to listen on. The default can be reached only from this computer.
    allow_hosts : sequence of str
        More names that the server answers to, such as the name of this computer in the network.
    stages_path : Path, optional
        Another file about the simulations, see `load_stage_progress`.

    Returns
    -------
    http.server.ThreadingHTTPServer
        The server, already bound to its port. It starts to answer with `serve_forever()`.

    Raises
    ------
    ValueError
        If `host` or one of the `allow_hosts` is not a host name.
    OSError
        If the port is in use, or the address does not belong to this computer.
    OverflowError
        If `port` is not between 0 and 65535.
    """
    exp_root = Path(root).resolve()
    # The names it answers to, besides those in `_LOOPBACK`.
    names = {host_name(n) for n in allow_hosts}
    if host not in _WILDCARD_HOSTS:
        names.add(host_name(host))
    return _DashboardServer((host, port), exp_root=exp_root, names=names, stages_path=stages_path)


def serve_dashboard(
    root: Path | str,
    port: int = 8765,
    open_browser: bool = False,
    host: str = "127.0.0.1",
    *,
    allow_hosts: Sequence[str] = (),
    stages_path: Path | None = None,
) -> None:
    """Serve the live page of a project until somebody presses Ctrl+C.

    Parameters
    ----------
    root, port, host, allow_hosts, stages_path
        As in `create_server`. If `host` can be reached from other computers, a warning says what they could do.
    open_browser : bool
        Open the page in the browser of this computer as well.
    """
    server = create_server(root, port=port, host=host, allow_hosts=allow_hosts, stages_path=stages_path)
    actual_port = server.server_address[1]
    display_host = "127.0.0.1" if host in _WILDCARD_HOSTS else host
    url = f"http://{display_host}:{actual_port}/"
    if not _LOOPBACK.fullmatch(host):
        print(
            f"warning: other machines can reach --host {host}, and this server has no login. Anybody who "
            "can connect can read the project, run its workflow and use the LLM keys in this server's "
            f"environment. Safer: leave out --host and run `ssh -L {actual_port}:127.0.0.1:{actual_port} "
            "host` on your own computer. The server answers only to localhost, --host and --allow-host names.",
            file=sys.stderr,
        )
    print(f"live dashboard -> {url} (bound to {host}:{actual_port}, Ctrl+C to stop)")
    if open_browser:
        launch_browser(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def _argument_parser() -> argparse.ArgumentParser:
    """The options of the command."""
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
        help="bind address for --serve (default: 127.0.0.1). For a server on another machine keep "
        "the default and run `ssh -L 8765:127.0.0.1:8765 host` on your own; the dashboard has no login",
    )
    ap.add_argument(
        "--allow-host",
        action="append",
        default=[],
        type=host_name,
        metavar="NAME",
        help="with --serve, also answer to this host name or address in the browser's address bar "
        "(repeatable; localhost and the --host address always work)",
    )
    ap.add_argument("--port", type=int, default=8765, help="port for --serve (default: 8765)")
    ap.add_argument(
        "--stages",
        type=Path,
        default=None,
        help="optional stages.toml or campaign_status.json path for top stage progress bar",
    )
    return ap


def _open_or_print_address(page: Path) -> None:
    """Open a saved page in the browser. Where that is not possible, print its address."""
    if not open_dashboard(page):
        print(f"open in browser: {page.resolve().as_uri()}")


@command
def main(argv: list[str] | None = None) -> int:
    """The command `claimcheck-dashboard`: one page, an index of several projects, or the live page."""
    ap = _argument_parser()
    a = ap.parse_intermixed_args(argv)
    # Several projects: a page for each, and the index.
    if a.multi:
        if a.serve or a.stages:
            ap.error("--multi only writes files. It does not go together with --serve or --stages")
        idx = build_multi(a.multi, a.out or a.output or Path("campaign_dashboard"), title=a.title)
        print(f"campaign dashboard -> {idx}")
        if a.do_open:
            _open_or_print_address(idx)
        return 0
    if a.root is None:
        ap.error("provide an experiment directory <root> or pass --multi <dir1> [<dir2> ...]")
    if a.stages and not a.stages.is_file():
        ap.error(f"--stages: there is no file {a.stages}")
    # One project, saved as one file.
    if not a.serve:
        out = build(a.root, a.output, stages_path=a.stages)
        print(f"dashboard -> {out}")
        if a.do_open:
            _open_or_print_address(out)
        return 0
    # The live page. A new project has no results yet, so there is nothing to write to a file. The server starts
    # anyway: its page has the button that makes them.
    if not a.root.is_dir():
        ap.error(f"{a.root} is not a directory")
    try:
        print(f"dashboard -> {build(a.root, a.output, stages_path=a.stages)}")
    except (OSError, ProjectError) as exc:
        print(f"no dashboard file written yet ({exc})")
    try:
        serve_dashboard(
            a.root,
            port=a.port,
            open_browser=a.do_open,
            host=a.host,
            allow_hosts=a.allow_host,
            stages_path=a.stages,
        )
    except (OSError, OverflowError, ValueError) as exc:
        ap.error(f"cannot listen on {a.host}, port {a.port}: {exc}. Name another with --host or --port")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
