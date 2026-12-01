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
import http.server
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import webbrowser
from pathlib import Path

#: Control and known-answer markers: rendered with neutral --ctl status colour rather than result colour.
_CONTROL_RE = re.compile(r"(?:^|_)(?:CONTROL|KNOWN_ANSWER|BASELINE|DEGENERATE)(?:$|_)", re.I)

#: Reference phosphor-terminal palette and square layout.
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
.llm-grid{display:grid;grid-template-columns:repeat(4,minmax(160px,1fr));gap:10px;margin:8px 0}
@media(max-width:900px){.llm-grid{grid-template-columns:1fr}}
input,select,textarea,button{font:inherit;background:#030704;color:var(--fg);border:1px solid var(--line);padding:6px 8px;width:100%}
button{cursor:pointer;width:auto;padding:6px 14px;border-color:var(--accent);font-weight:700;text-transform:uppercase;letter-spacing:.08em}
button:hover{background:#0b2413}
label{display:block;font-size:11.5px;color:var(--mut);text-transform:uppercase;letter-spacing:.08em;margin-bottom:3px}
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


def _local_gpu_status() -> str:
    """Read-only probe of the local GPU (for MD / scoring runs) via nvidia-smi."""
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
                sugg = str(q.get("suggested_experiment") or "")
                ans_html = (
                    (f"<div style='border-left:2px solid var(--warn);padding-left:10px;margin-bottom:8px'>"
                     f"<div><strong>Claimcheck suggestion</strong></div>"
                     f"<div>{html.escape(sugg)}</div></div>" if sugg else "")
                    + "<div class='nofig'>Unanswered by operator/LLM. Run <code>python -m claimcheck.propose . --llm</code> "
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

    llm_context = json.dumps({
        "project": claims.get("project", root.name),
        "verdicts": verdicts,
        "relationships": [
            {"id": r.get("id"), "method": r.get("method"), "claimed": r.get("claimed"),
             "claimed_range": r.get("claimed_range"), "estimate": r.get("estimate"),
             "ci_lo": r.get("ci_lo"), "ci_hi": r.get("ci_hi"), "verdict": r.get("verdict"), "why": r.get("why")}
            for r in rels
        ],
        "open_questions": [{"id": q.get("id"), "kind": q.get("kind"), "question": q.get("question")} for q in proposals_list],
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
        "{\"mcpServers\":{\"claimcheck\":{\"command\":\"" + html.escape(py_exe) + "\",\"args\":[\"-m\",\"claimcheck.mcp_server\",\"" + html.escape(str(root)) + "\"]}}}"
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
    claude_cmd = f"claude mcp add -s user claimcheck --env PYTHONPATH={repo_root} -- {py_exe} -m claimcheck.mcp_server {root}"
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
        "<div class='sub'><strong>Claude Code (run this in your terminal):</strong></div>"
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
        + ("<div id='panel-step-2' style='border-top:1px solid var(--line);padding-top:8px;margin-top:8px'>"
           "<div class='sub'><strong>Allowed experiment procedures in this lab (only these two):</strong></div>"
           "<pre style='margin:6px 0 0;white-space:pre-wrap;font-size:12px;background:#030704;border:1px solid var(--line);padding:8px'>"
           "1) claimcheck_roll_dice(die_ids=['die_01','die_02','die_03'], n_sessions=60, rolls_per_session=10, surface='felt', out_csv='data/b1.csv')\n"
           "   -> enforces instrument limit: at most 3 dice per call out of die_01..die_10; surfaces: 'felt' or 'glass'.\n"
           "2) claimcheck_get_dice_statistics(csv_path='data/b1.csv')\n"
           "   -> descriptive counts and means only (not verdicts).\n"
           "3) claimcheck_register_claim(toml_block='[[datasets]] ... [[relationships]] ...')\n"
           "4) claimcheck_run_snakemake(target='all')  -> adjudicates claims, draws 1 figure/claim, updates graph.ttl &amp; dashboard.html."
           "</pre></div>"
           if has_dice_lab else "")
        + "</section>"
    )

    empty_banner = (
        "<section class='card' id='sec-empty'><div class='nofig'>[WAITING FOR YOUR LLM VIA MCP] "
        "No experiments have been run yet. Connect your LLM to the MCP server above so it can call "
        + ("<code>claimcheck_roll_dice</code> and <code>claimcheck_get_dice_statistics</code>, " if has_dice_lab else "")
        + "register claims with <code>claimcheck_register_claim</code>, and run <code>claimcheck_run_snakemake</code>. "
        "Click <strong>[REFRESH DASHBOARD]</strong> after each run to view new claims (one per figure) and open questions.</div></section>"
        if not rels else ""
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
        if has_dice_lab else ""
    )

    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>claimcheck :: {project}</title>"
        f"<style>{_CSS}</style></head><body><div class='wrap'>"
        f"<h1>claimcheck :: {project}</h1>"
        f"<div class='sub'>Directory: {html.escape(str(root))}</div>"
        f"<div class='sub'>{html.escape(_local_gpu_status())}</div>"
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
        + brief_panel
        + mcp_banner
        + empty_banner
        + ("<h2 id='sec-claims'>Claims Summary</h2>"
           "<table><thead><tr>"
           "<th>Claim</th><th>Method</th><th>Claimed</th><th>Estimate</th><th>95% CI</th>"
           "<th>Unit (N)</th><th>p</th><th>R2</th><th>Verdict</th>"
           "</tr></thead><tbody>"
           + "".join(table_rows)
           + "</tbody></table>"
           "<h2>Claims, One Per Figure</h2>"
           + "".join(cards) if rels else "")
        + proposals_section
        + llm_panel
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


def _dashboard_state(exp_root: Path) -> dict:
    claims_path = exp_root / "results" / "claims.json"
    claims = json.loads(claims_path.read_text()) if claims_path.is_file() else {}
    rels = claims.get("relationships") or []
    proposals_path = exp_root / "results" / "proposals.json"
    proposals_doc = json.loads(proposals_path.read_text()) if proposals_path.is_file() else None
    questions = (proposals_doc.get("questions") or []) if proposals_doc else []
    return {
        "project": claims.get("project", exp_root.name),
        "verdicts": claims.get("verdicts") or {},
        "relationships": [
            {
                "id": r.get("id"), "method": r.get("method"), "claimed": r.get("claimed"),
                "claimed_range": r.get("claimed_range"), "estimate": r.get("estimate"),
                "ci_lo": r.get("ci_lo"), "ci_hi": r.get("ci_hi"), "verdict": r.get("verdict"), "why": r.get("why"),
            }
            for r in rels
        ],
        "open_questions": [{"id": q.get("id"), "kind": q.get("kind"), "question": q.get("question")} for q in questions],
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
        default_ep = "http://localhost:11434/v1/chat/completions" if prov == "ollama" else "https://api.openai.com/v1/chat/completions"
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


def create_server(root: Path | str, port: int = 8765) -> http.server.ThreadingHTTPServer:
    """Create the live dashboard HTTP server (GET / renders fresh HTML, POST /api/ask calls the LLM)."""
    exp_root = Path(root).resolve()

    class _Handler(http.server.BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            body = render(exp_root).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):  # noqa: N802
            route = self.path.rstrip("/")
            if route == "/api/connect-mcp":
                try:
                    from claimcheck import mcp_server as _mcp
                    info = _mcp.connect_claude_mcp(exp_root)
                    self._send_json(200, info)
                except Exception as exc:  # noqa: BLE001
                    self._send_json(502, {"ok": False, "error": str(exc)})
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
                    exp_root,
                    provider=str(req.get("provider", "claude-cli")),
                    prompt=prompt,
                    model=str(req.get("model", "")),
                    url=str(req.get("url", "")),
                    api_key=str(req.get("api_key", "")),
                )
                self._send_json(200, {"ok": True, "by": by, "reply": reply})
            except Exception as exc:  # noqa: BLE001
                self._send_json(502, {"ok": False, "error": str(exc)})

        def log_message(self, format, *args):  # noqa: A002
            return

    return http.server.ThreadingHTTPServer(("127.0.0.1", port), _Handler)


def serve_dashboard(root: Path | str, port: int = 8765, open_browser: bool = False) -> None:
    """Serve a live-rebuilding dashboard over HTTP on 127.0.0.1 so [REFRESH DASHBOARD] and [ASK LLM] work without CORS."""
    server = create_server(root, port=port)
    actual_port = server.server_address[1]
    url = f"http://127.0.0.1:{actual_port}/"
    print(f"live dashboard -> {url} (Ctrl+C to stop)")
    if open_browser and not (sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))):
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m claimcheck.dashboard",
                                 description="Build or serve a self-contained HTML dashboard (one figure per claim).")
    ap.add_argument("root", type=Path, help="experiment directory containing results/claims.json")
    ap.add_argument("output", type=Path, nargs="?", help="output HTML path (default: <root>/results/dashboard.html)")
    ap.add_argument("--open", dest="do_open", action="store_true",
                    help="open the built dashboard in the default browser when a display is available")
    ap.add_argument("--serve", action="store_true",
                    help="serve a live-rebuilding dashboard over http://127.0.0.1:<port>/")
    ap.add_argument("--port", type=int, default=8765, help="port for --serve (default: 8765)")
    a = ap.parse_args(argv)
    out = build(a.root, a.output)
    print(f"dashboard -> {out}")
    if a.serve:
        serve_dashboard(a.root, port=a.port, open_browser=a.do_open)
        return 0
    if a.do_open:
        opened = open_dashboard(out)
        if not opened:
            print(f"open in browser: {out.resolve().as_uri()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
