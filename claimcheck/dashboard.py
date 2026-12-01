"""Build a self-contained phosphor-terminal HTML dashboard for one claimcheck experiment.

    python -m claimcheck.dashboard <experiment-dir> [output.html] [--open]

Reads only files claimcheck already wrote (`results/claims.json`, `figures/claims/`,
and optional `results/belief.json`). Every claim is shown in its own card with its
verdict, estimate, 95% interval, resampling unit, p value, R squared, companion
commentary, and embedded PNG figure (one figure per claim).

Needs only the standard library; figures are base64-inlined so the single HTML file
renders with no network access and survives copying to another machine.
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import os
import re
import sys
import webbrowser
from pathlib import Path

#: Control and known-answer markers: rendered with neutral --ctl status colour rather than result colour.
_CONTROL_RE = re.compile(r"(?:^|_)(?:CONTROL|KNOWN_ANSWER|BASELINE|DEGENERATE)(?:$|_)", re.I)

#: Reference phosphor-terminal palette and square layout copied from /home/ben/code/shared/dashboard/build_dashboard.py.
_CSS = """
:root{
--bg:#050a06;--fg:#3bff6e;--mut:#1f9c45;--line:#0e3d1e;--card:#07140b;
--ok:#0ca30c;--bad:#ff4d4d;--unv:#6f8f78;--accent:#3bff6e;--warn:#fab219;
--ctl:#64796f;--glow:0 0 6px rgba(59,255,110,.35);color-scheme:dark;}
*{box-sizing:border-box;border-radius:0}
body{margin:0;background:var(--bg);color:var(--fg);
font:14px/1.6 "Share Tech Mono","Courier New",Courier,"Liberation Mono",ui-monospace,monospace;
font-variant-numeric:tabular-nums;
text-shadow:0 0 1px rgba(59,255,110,.18)}
body::before{content:"";position:fixed;inset:0;pointer-events:none;z-index:9;
background:repeating-linear-gradient(to bottom,rgba(0,0,0,0) 0 2px,rgba(0,0,0,.14) 2px 4px);
opacity:.5}
@media(prefers-reduced-motion:reduce){body::before{display:none}}
.wrap{max-width:1500px;margin:0 auto;padding:22px 16px 80px}
h1{font-family:"VT323","Share Tech Mono",ui-monospace,monospace;
font-size:32px;margin:0 0 4px;font-weight:400;letter-spacing:.06em;
text-transform:uppercase;text-shadow:var(--glow);line-height:1.1}
h1::before{content:"> "}
h2{font-family:"VT323","Share Tech Mono",ui-monospace,monospace;
font-size:21px;margin:28px 0 10px;font-weight:400;letter-spacing:.1em;
text-transform:uppercase;color:var(--accent);text-shadow:var(--glow);
border-bottom:1px solid var(--line);padding-bottom:4px}
h2::before{content:"// "}
.sub{color:var(--mut);font-size:13px;margin:2px 0 12px}
.meta{display:flex;flex-wrap:wrap;gap:14px;margin:10px 0 18px;font-size:13px;color:var(--mut)}
.meta span{border:1px solid var(--line);padding:4px 9px;background:var(--card)}
.card{background:var(--card);border:1px solid var(--line);padding:14px 16px;margin-bottom:14px}
.card-head{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:10px;
border-bottom:1px solid var(--line);padding-bottom:8px;margin-bottom:10px}
.cid{font-size:15px;font-weight:700;color:var(--fg)}
.badge{display:inline-block;padding:2px 8px;font-size:12px;font-weight:700;letter-spacing:.08em;
text-transform:uppercase;border:1px solid currentColor}
.v-agrees{color:var(--ok)}
.v-refuted{color:var(--bad)}
.v-unverifiable{color:var(--unv)}
.v-ctl{color:var(--ctl)}
.card-grid{display:grid;grid-template-columns:minmax(320px,1fr) minmax(320px,1.25fr);gap:16px;align-items:start}
@media(max-width:900px){.card-grid{grid-template-columns:1fr}}
.figbox{background:#ffffff;border:1px solid var(--line);padding:6px}
.figbox img{display:block;width:100%;height:auto}
.nofig{border:1px dashed var(--line);padding:18px;color:var(--mut);font-size:13px}
table{width:100%;border-collapse:collapse;font-size:13px;margin:8px 0 18px}
th,td{border:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}
th{color:var(--mut);text-transform:uppercase;font-size:11.5px;letter-spacing:.08em;background:var(--card)}
a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline}
.kv{display:grid;grid-template-columns:130px 1fr;gap:4px 10px;font-size:13px;margin:0 0 10px}
.kv dt{color:var(--mut)}
.kv dd{margin:0;word-break:break-word}
.commentary{margin-top:10px;padding-top:8px;border-top:1px solid var(--line);color:var(--mut);
font-size:12.5px;white-space:pre-wrap}
""".strip()


def _is_control(row: dict) -> bool:
    cid = str(row.get("id", ""))
    src = str((row.get("evidence") or {}).get("source", ""))
    return bool(_CONTROL_RE.search(cid)) or src.lower().startswith(("control:", "known answer:", "random control:"))


def _fmt_num(val) -> str:
    if val is None:
        return "-"
    if isinstance(val, list):
        parts = ["open" if x is None else f"{x:g}" if isinstance(x, (int, float)) else str(x) for x in val]
        return "[" + ", ".join(parts) + "]"
    if isinstance(val, float):
        return f"{val:.4g}" if abs(val) < 1e-3 and val != 0 else f"{val:.3f}"
    return str(val)


def _badge_class(row: dict) -> str:
    if _is_control(row):
        return "v-ctl"
    v = row.get("verdict", "")
    if v == "agrees":
        return "v-agrees"
    if v == "refuted":
        return "v-refuted"
    return "v-unverifiable"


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


def _figure_for(root: Path, row: dict, fig_index: dict[str, dict]) -> tuple[Path | None, Path | None]:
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


def _inline_png(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def render(root: Path | str) -> str:
    """Build the self-contained HTML dashboard string for one claimcheck directory."""
    root = Path(root).resolve()
    claims_path = root / "results" / "claims.json"
    if not claims_path.is_file():
        raise FileNotFoundError(f"no verdicts file at {claims_path}; run `claimcheck.relate` first")
    claims = json.loads(claims_path.read_text())

    fig_index: dict[str, dict] = {}
    idx_path = root / "figures" / "claims" / "index.json"
    if idx_path.is_file():
        raw_idx = json.loads(idx_path.read_text())
        entries = raw_idx if isinstance(raw_idx, list) else raw_idx.get("figures", [])
        for entry in entries:
            if isinstance(entry, dict) and entry.get("id"):
                fig_index[str(entry["id"])] = entry

    belief_path = root / "results" / "belief.json"
    belief = json.loads(belief_path.read_text()) if belief_path.is_file() else None

    proposals_path = root / "results" / "proposals.json"
    proposals_doc = json.loads(proposals_path.read_text()) if proposals_path.is_file() else None
    if proposals_doc is None:
        from claimcheck import propose as _propose
        proposals_list = _propose.extract_questions(root)
    else:
        proposals_list = proposals_doc.get("questions") or []

    project = html.escape(str(claims.get("project", root.name)))
    verdicts = claims.get("verdicts") or {}
    rels = claims.get("relationships") or []
    n_spec = int(claims.get("n_spec_errors") or 0)

    table_rows: list[str] = []
    cards: list[str] = []
    for i, r in enumerate(rels):
        cid = str(r.get("id") or f"claim_{i + 1}")
        anchor = f"claim-{re.sub(r'[^A-Za-z0-9_-]+', '-', cid)}"
        verdict = str(r.get("verdict", "unverifiable"))
        bcls = _badge_class(r)
        target = r["claimed_range"] if r.get("claimed_range") is not None else r.get("claimed")
        est = _fmt_num(r.get("estimate"))
        ci = f"[{_fmt_num(r.get('ci_lo'))}, {_fmt_num(r.get('ci_hi'))}]" if r.get("ci_lo") is not None else "-"
        unit = str(r.get("resampling_unit") or "-")
        n_units = r.get("n_units")
        unit_text = f"{unit} ({n_units})" if n_units is not None else unit
        pv = _fmt_num(r.get("p_value"))
        r2 = _fmt_num(r.get("r_squared"))

        table_rows.append(
            f"<tr>"
            f"<td><a href='#{html.escape(anchor)}'>{html.escape(cid)}</a></td>"
            f"<td>{html.escape(str(r.get('method', '')))}</td>"
            f"<td>{html.escape(_fmt_num(target))}</td>"
            f"<td>{html.escape(est)}</td>"
            f"<td>{html.escape(ci)}</td>"
            f"<td>{html.escape(unit_text)}</td>"
            f"<td>{html.escape(pv)}</td>"
            f"<td>{html.escape(r2)}</td>"
            f"<td><span class='badge {bcls}'>{html.escape(verdict)}</span></td>"
            f"</tr>"
        )

        png_path, md_path = _figure_for(root, r, fig_index)
        if png_path is not None:
            fig_html = f"<div class='figbox'><img src='{_inline_png(png_path)}' alt='{html.escape(cid)}'></div>"
        else:
            fig_html = "<div class='nofig'>[no figure rendered at figures/claims/" + html.escape(cid) + ".png]</div>"

        commentary_html = ""
        if md_path is not None:
            commentary_html = f"<div class='commentary'>{html.escape(md_path.read_text().strip())}</div>"

        why = html.escape(str(r.get("why", "")))
        src = html.escape(str((r.get("evidence") or {}).get("source", "")).strip())
        cards.append(
            f"<section class='card' id='{html.escape(anchor)}'>"
            f"<div class='card-head'>"
            f"<span class='cid'>{html.escape(cid)}</span>"
            f"<span class='badge {bcls}'>{html.escape(verdict)}</span>"
            f"</div>"
            f"<div class='card-grid'>"
            f"<div>"
            f"<dl class='kv'>"
            f"<dt>Method</dt><dd>{html.escape(str(r.get('method', '')))} ({html.escape(str(r.get('kind', '')))})</dd>"
            f"<dt>Columns</dt><dd>{html.escape(str(r.get('x', '')))} ~ {html.escape(str(r.get('y', '')))}</dd>"
            f"<dt>Claimed</dt><dd>{html.escape(_fmt_num(target))}</dd>"
            f"<dt>Estimate</dt><dd>{html.escape(est)}</dd>"
            f"<dt>95% CI</dt><dd>{html.escape(ci)}</dd>"
            f"<dt>Resampling unit</dt><dd>{html.escape(unit_text)}</dd>"
            f"<dt>p value</dt><dd>{html.escape(pv)}</dd>"
            f"<dt>R squared</dt><dd>{html.escape(r2)}</dd>"
            f"<dt>Verdict</dt><dd>{why}</dd>"
            + (f"<dt>Evidence</dt><dd>{src}</dd>" if src else "")
            + f"</dl>{commentary_html}</div>"
            f"<div>{fig_html}</div>"
            f"</div></section>"
        )

    proposals_section = ""
    if proposals_list:
        q_cards: list[str] = []
        for q in proposals_list:
            ans = q.get("answer")
            if ans:
                ans_html = (
                    f"<div style='border-left:2px solid var(--ok);padding-left:10px'>"
                    f"<div><strong>Proposed experiment</strong> "
                    f"<span class='sub'>({html.escape(str(ans.get('answered_by', 'operator')))}, "
                    f"{html.escape(str(ans.get('answered_at', '')))})</span></div>"
                    f"<div>{html.escape(str(ans.get('proposed_experiment', '')))}</div>"
                    + (f"<div class='sub'>Expected cost: {html.escape(str(ans['expected_cost']))}</div>" if ans.get("expected_cost") else "")
                    + (f"<pre style='margin:6px 0 0;white-space:pre-wrap;font-size:12px;color:var(--fg)'>{html.escape(str(ans['next_claim_toml']))}</pre>"
                       if ans.get("next_claim_toml") else "")
                    + "</div>"
                )
                status_badge = "<span class='badge v-agrees'>answered</span>"
            else:
                ans_html = (
                    "<div class='nofig'>Unanswered. Run <code>python -m claimcheck.propose . --llm</code> "
                    "or connect an MCP agent via <code>python -m claimcheck.mcp_server .</code> to write an answer beside this question.</div>"
                )
                status_badge = "<span class='badge v-unverifiable'>open</span>"
            q_cards.append(
                f"<section class='card'>"
                f"<div class='card-head'>"
                f"<span class='cid'>{html.escape(str(q.get('id', '')))} "
                f"<span class='sub'>[{html.escape(str(q.get('kind', '')))}]</span></span>"
                f"{status_badge}</div>"
                f"<div class='card-grid'>"
                f"<div><strong>Question</strong><div>{html.escape(str(q.get('question', '')))}</div></div>"
                f"<div>{ans_html}</div>"
                f"</div></section>"
            )
        proposals_section = "<h2>Open Questions and Proposed Experiments</h2>" + "".join(q_cards)

    belief_section = ""
    if belief is not None:
        belief_section = (
            "<h2>Belief Propagation</h2>"
            f"<section class='card'><pre style='margin:0;white-space:pre-wrap;font-size:12.5px'>"
            f"{html.escape(json.dumps(belief, indent=2)[:4000])}</pre></section>"
        )

    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>claimcheck :: {project}</title>"
        f"<style>{_CSS}</style></head><body><div class='wrap'>"
        f"<h1>claimcheck :: {project}</h1>"
        f"<div class='sub'>Directory: {html.escape(str(root))}</div>"
        f"<div class='meta'>"
        f"<span>CLAIMS: {len(rels)}</span>"
        f"<span class='v-agrees'>AGREES: {verdicts.get('agrees', 0)}</span>"
        f"<span class='v-refuted'>REFUTED: {verdicts.get('refuted', 0)}</span>"
        f"<span class='v-unverifiable'>UNVERIFIABLE: {verdicts.get('unverifiable', 0)}</span>"
        f"<span>SPEC ERRORS: {n_spec}</span>"
        f"<span>OPEN QUESTIONS: {len(proposals_list)}</span>"
        f"<span>RELATE: {html.escape(str(claims.get('relate_sha256', '-')))}</span>"
        f"<span>CONTEXT: {html.escape(str(claims.get('context_sha256', '-')))}</span>"
        f"</div>"
        "<h2>Claims Summary</h2>"
        "<table><thead><tr>"
        "<th>Claim</th><th>Method</th><th>Claimed</th><th>Estimate</th><th>95% CI</th>"
        "<th>Unit (N)</th><th>p</th><th>R2</th><th>Verdict</th>"
        "</tr></thead><tbody>"
        + "".join(table_rows)
        + "</tbody></table>"
        "<h2>Claims, One Per Figure</h2>"
        + "".join(cards)
        + proposals_section
        + belief_section
        + "</div></body></html>\n"
    )


def build(root: Path | str, output: Path | str | None = None) -> Path:
    """Write the self-contained HTML dashboard and return its path."""
    root = Path(root).resolve()
    out = Path(output) if output is not None else root / "results" / "dashboard.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(root), encoding="utf-8")
    return out


def open_dashboard(path: Path | str) -> bool:
    """Open the built dashboard in the default browser when a display is available."""
    uri = Path(path).resolve().as_uri()
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False
    return bool(webbrowser.open(uri))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m claimcheck.dashboard",
                                 description="Build a self-contained HTML dashboard (one figure per claim).")
    ap.add_argument("root", type=Path, help="experiment directory containing results/claims.json")
    ap.add_argument("output", type=Path, nargs="?", help="output HTML path (default: <root>/results/dashboard.html)")
    ap.add_argument("--open", dest="do_open", action="store_true",
                    help="open the built dashboard in the default browser when a display is available")
    a = ap.parse_args(argv)
    out = build(a.root, a.output)
    print(f"dashboard -> {out}")
    if a.do_open:
        opened = open_dashboard(out)
        if not opened:
            print(f"open in browser: {out.resolve().as_uri()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
