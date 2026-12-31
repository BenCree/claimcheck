"""Put the model answer of tutorial 1 into model_answer_dashboard.pdf. It gives the answer away.

The PDF has a summary, a graph of what rests on what, the open questions with their answers, and a figure for each
claim. Estimates and intervals are read from results/claims.json. The Snakefile one folder up runs this.
"""

from __future__ import annotations

import json
import math
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = ROOT / "model_answer_dashboard.pdf"


def _fmt_est_ci(by_id: dict[str, dict], cid: str) -> str:
    """What the data gave for one claim, with its 95% interval, as text, or "n/a" if it has no number."""
    r = by_id.get(cid) or {}
    est = r.get("estimate")
    lo, hi = r.get("ci_lo"), r.get("ci_hi")
    if isinstance(est, (int, float)) and isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
        return f"{est:.3f} [{lo:.3f}, {hi:.3f}]"
    if isinstance(est, (int, float)):
        return f"{est:.3f}"
    return "n/a"


def _page_summary(pdf: PdfPages, claims: dict, belief: dict, graph_ttl_lines: int) -> None:
    """The first page: the answer in four sentences, and one line for each claim."""
    fig = plt.figure(figsize=(11, 8.5), facecolor="#050a06")
    ax = fig.add_axes([0.04, 0.04, 0.92, 0.92], facecolor="#050a06")
    ax.axis("off")

    v = claims.get("verdicts") or {}
    rels = claims.get("relationships") or []
    by_id = {r["id"]: r for r in rels}
    n_belief = len(belief.get("claims") or [])

    ax.text(
        0.0,
        0.97,
        "> CLAIMCHECK MODEL ANSWER DASHBOARD :: T001 (10 DICE, MAX 3/ROLL)",
        color="#3bff6e",
        fontsize=14,
        fontweight="bold",
        family="monospace",
        va="top",
    )
    ax.text(
        0.0,
        0.935,
        f"Project: {claims['project']} | Claims: {len(rels)} "
        f"(Agrees: {v.get('agrees', 0)}, Refuted: {v.get('refuted', 0)}, "
        f"Unverifiable: {v.get('unverifiable', 0)})\n"
        f"Belief edges: {n_belief} | graph.ttl: {graph_ttl_lines} lines | "
        f"relate_sha256: {claims.get('relate_sha256')}",
        color="#1f9c45",
        fontsize=8.3,
        family="monospace",
        va="top",
        linespacing=1.35,
    )

    d4 = _fmt_est_ci(by_id, "D04_die_04_fair_felt")
    b1 = _fmt_est_ci(by_id, "B1_die_04_minus_die_01_mean_diff")
    b2b = _fmt_est_ci(by_id, "B2b_die_04_six_rate_binomial_count")
    d7f = _fmt_est_ci(by_id, "D07_die_07_fair_felt")
    p2 = _fmt_est_ci(by_id, "P2_die_07_glass_minus_felt")
    ci1 = _fmt_est_ci(by_id, "CI1_die_04_pilot_10_sessions")
    ci2 = _fmt_est_ci(by_id, "CI2_die_04_powered_60_sessions")
    ci4 = _fmt_est_ci(by_id, "CI4_eight_of_eight_clopper_pearson")

    ax.text(
        0.0,
        0.885,
        "// CONCLUSION (DYNAMICALLY READ FROM results/claims.json)",
        color="#3bff6e",
        fontsize=11,
        fontweight="bold",
        family="monospace",
        va="top",
    )
    # Only the numbers in here are read from the results. If a verdict changes, change the words as well.
    concl_lines = [
        "1. Eight dice (die_01, die_02, die_03, die_05, die_06, die_08, die_09, die_10) "
        "agree with the fair null (mean 3.500) on felt. Only die_07 was rolled on glass.",
        f"2. die_04 is loaded on felt: mean {d4}. New rolls confirm it: paired excess over die_01 "
        f"{b1}, single-roll P(6) {b2b}.",
        f"3. die_07 is fair on felt ({d7f}) and loaded on glass (glass - felt = {p2}); "
        "mixing surfaces refutes pool_check.",
        f"4. Pilot n=10 sessions on die_04 is unverifiable on [3.60, 5.0] ({ci1}); "
        f"n=60 resolves ({ci2}); 8/8 CP gives {ci4}.",
    ]
    concl = "\n".join(textwrap.fill(ln, width=102, subsequent_indent="   ") for ln in concl_lines)
    ax.text(
        0.0,
        0.85,
        concl,
        color="#d7ffe2",
        fontsize=8.2,
        family="monospace",
        va="top",
        linespacing=1.35,
    )

    ax.text(
        0.0,
        0.655,
        "// ADJUDICATED CLAIMS SUMMARY",
        color="#3bff6e",
        fontsize=11,
        fontweight="bold",
        family="monospace",
        va="top",
    )
    header = f"{'CLAIM ID':<38} {'METHOD':<15} {'EST':>7} {'95% CI':<19} {'VERDICT':<12}"
    y = 0.622
    ax.text(0.0, y, header, color="#1f9c45", fontsize=7.3, family="monospace", va="top")
    step = min(0.0235, 0.58 / max(1, len(rels)))
    y -= step
    for r in rels:
        est = f"{r['estimate']:.3f}" if r.get("estimate") is not None else "-"
        ci = f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]" if r.get("ci_lo") is not None else "-"
        verdict = str(r.get("verdict", ""))
        col = "#ff4d4d" if verdict == "refuted" else ("#0ca30c" if verdict == "agrees" else "#6f8f78")
        line = f"{r['id'][:37]:<38} {r['method'][:14]:<15} {est:>7} {ci:<19} {verdict.upper():<12}"
        ax.text(0.0, y, line, color=col, fontsize=7.3, family="monospace", va="top")
        y -= step

    pdf.savefig(fig, facecolor=fig.get_facecolor())
    plt.close(fig)


def _page_ontology_graph(pdf: PdfPages, belief: dict, graph_ttl_path: Path) -> None:
    """What rests on what: the boxes and arrows of results/belief.json, and the first lines of results/graph.ttl."""
    fig = plt.figure(figsize=(11, 8.5), facecolor="#050a06")
    ax = fig.add_axes([0.04, 0.06, 0.92, 0.86], facecolor="#07140b")
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.25, 1.25)
    ax.axis("off")

    fig.text(
        0.04,
        0.96,
        "> ONTOLOGY & BELIEF PROPAGATION GRAPH (results/graph.ttl + results/belief.json)",
        color="#3bff6e",
        fontsize=13,
        fontweight="bold",
        family="monospace",
        va="top",
    )

    nodes = belief.get("nodes") or []
    claims = belief.get("claims") or []
    pos: dict[str, tuple[float, float]] = {}
    n = max(1, len(nodes))
    for i, node in enumerate(nodes):
        ang = math.pi / 2 - 2 * math.pi * i / n
        pos[node["id"]] = (0.95 * math.cos(ang), 0.72 * math.sin(ang))

    status_color = {
        "measured": "#0ca30c",
        "falsified": "#ff4d4d",
        "assumed": "#fab219",
        "untested": "#6f8f78",
    }
    for c in claims:
        s, o = c.get("subject", ""), c.get("object", "")
        if s not in pos or o not in pos:
            continue
        x1, y1 = pos[s]
        x2, y2 = pos[o]
        st = str(c.get("status", "assumed"))
        col = status_color.get(st, "#3bff6e")
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={"arrowstyle": "->", "color": col, "lw": 2.0, "shrinkA": 28, "shrinkB": 28},
        )
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(
            mx,
            my + 0.05,
            f"{c.get('predicate')}\n[{st}]",
            color=col,
            fontsize=8,
            family="monospace",
            ha="center",
            va="center",
            bbox={"facecolor": "#050a06", "edgecolor": col, "pad": 2.5},
        )

    for node in nodes:
        nid = node["id"]
        x, y = pos[nid]
        label = f"{nid}\n({node.get('kind', '')})"
        ax.text(
            x,
            y,
            label,
            color="#3bff6e",
            fontsize=8.5,
            fontweight="bold",
            family="monospace",
            ha="center",
            va="center",
            bbox={"facecolor": "#050a06", "edgecolor": "#3bff6e", "lw": 1.4, "pad": 6},
        )

    ttl_lines = graph_ttl_path.read_text(encoding="utf-8").splitlines()[:12] if graph_ttl_path.is_file() else []
    ttl_preview = "\n".join(ttl_lines)
    ax.text(
        -1.40,
        -1.18,
        f"RDF Turtle excerpt (results/graph.ttl):\n{ttl_preview}",
        color="#6f8f78",
        fontsize=6.5,
        family="monospace",
        va="bottom",
        ha="left",
    )

    pdf.savefig(fig, facecolor=fig.get_facecolor())
    plt.close(fig)


def _page_reasoning(pdf: PdfPages, proposals: dict) -> None:
    """The open questions with their answers, on as many pages as they need."""
    fig = plt.figure(figsize=(11, 8.5), facecolor="#050a06")
    ax = fig.add_axes([0.04, 0.04, 0.92, 0.92], facecolor="#050a06")
    ax.axis("off")

    ax.text(
        0.0,
        0.97,
        "> OPEN QUESTIONS, SUGGESTED EXPERIMENTS, AND MODEL-ANSWER REASONING",
        color="#3bff6e",
        fontsize=13,
        fontweight="bold",
        family="monospace",
        va="top",
    )
    y = 0.92
    for q in proposals.get("questions") or []:
        if y < 0.08:
            pdf.savefig(fig, facecolor=fig.get_facecolor())
            plt.close(fig)
            fig = plt.figure(figsize=(11, 8.5), facecolor="#050a06")
            ax = fig.add_axes([0.04, 0.04, 0.92, 0.92], facecolor="#050a06")
            ax.axis("off")
            y = 0.95
        ax.text(
            0.0,
            y,
            f"[{q['kind'].upper()}] {q['id']}",
            color="#3bff6e",
            fontsize=9.5,
            fontweight="bold",
            family="monospace",
            va="top",
        )
        y -= 0.025
        q_wrapped = textwrap.fill(f"Q: {q['question']}", width=112)
        ax.text(0.01, y, q_wrapped, color="#1f9c45", fontsize=8, family="monospace", va="top")
        y -= 0.022 * (q_wrapped.count("\n") + 1) + 0.006
        ans = q.get("answer") or {}
        a_text = ans.get("proposed_experiment") or q.get("suggested_experiment") or ""
        who = ans.get("answered_by", "model_answer")
        a_wrapped = textwrap.fill(f"A ({who}): {a_text}", width=112)
        ax.text(0.01, y, a_wrapped, color="#d7ffe2", fontsize=8, family="monospace", va="top")
        y -= 0.022 * (a_wrapped.count("\n") + 1) + 0.022

    pdf.savefig(fig, facecolor=fig.get_facecolor())
    plt.close(fig)


def _pages_figures(pdf: PdfPages, claims: dict) -> None:
    """Two claims on each page, with the reason for the verdict and, if there is one, the figure."""
    rels = claims.get("relationships") or []
    for start in range(0, len(rels), 2):
        pair = rels[start : start + 2]
        fig = plt.figure(figsize=(11, 8.5), facecolor="#050a06")
        fig.text(
            0.04,
            0.97,
            f"> CLAIMS, ONE PER FIGURE ({start + 1}-{start + len(pair)} of {len(rels)})",
            color="#3bff6e",
            fontsize=12,
            fontweight="bold",
            family="monospace",
            va="top",
        )
        for idx, r in enumerate(pair):
            top = 0.91 if idx == 0 else 0.46
            cid = r["id"]
            verdict = str(r.get("verdict", "")).upper()
            col = "#ff4d4d" if verdict == "REFUTED" else ("#0ca30c" if verdict == "AGREES" else "#6f8f78")
            ci = f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]" if r.get("ci_lo") is not None else "-"
            est = f"{r['estimate']:.3f}" if r.get("estimate") is not None else "-"
            fig.text(
                0.04,
                top,
                f"{cid}  [{verdict}]  method={r['method']}  est={est}  95% CI={ci}",
                color=col,
                fontsize=9,
                fontweight="bold",
                family="monospace",
                va="top",
            )
            why = textwrap.fill(str(r.get("why", "")), width=115)
            fig.text(
                0.04,
                top - 0.025,
                why,
                color="#d7ffe2",
                fontsize=7.5,
                family="monospace",
                va="top",
            )
            png = ROOT / "figures" / "claims" / f"{cid}.png"
            if png.is_file():
                # The figure starts below the reason, which can be one line or five.
                height = 0.345 - 0.015 * why.count("\n")
                ax = fig.add_axes([0.08, top - 0.39, 0.84, height], facecolor="#ffffff")
                ax.imshow(mpimg.imread(str(png)))
                ax.axis("off")
        pdf.savefig(fig, facecolor=fig.get_facecolor())
        plt.close(fig)


def main() -> None:
    """Read the results and write the PDF."""
    claims = json.loads((ROOT / "results" / "claims.json").read_text(encoding="utf-8"))
    belief_path = ROOT / "results" / "belief.json"
    belief = json.loads(belief_path.read_text(encoding="utf-8")) if belief_path.is_file() else {}
    prop_path = ROOT / "results" / "proposals.json"
    proposals = json.loads(prop_path.read_text(encoding="utf-8")) if prop_path.is_file() else {}
    graph_path = ROOT / "results" / "graph.ttl"
    graph_lines = len(graph_path.read_text(encoding="utf-8").splitlines()) if graph_path.is_file() else 0

    with PdfPages(OUT_PDF) as pdf:
        _page_summary(pdf, claims, belief, graph_lines)
        _page_ontology_graph(pdf, belief, graph_path)
        _page_reasoning(pdf, proposals)
        _pages_figures(pdf, claims)
    print(f"model answer PDF -> {OUT_PDF} ({OUT_PDF.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
