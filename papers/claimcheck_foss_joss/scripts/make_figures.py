#!/usr/bin/env python3
"""Draw the Claimcheck architecture diagram (183 x 74 mm, 300 dpi) and companion sidecar."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

NAVY = "#111987"
TEAL = "#0b6e4f"
SLATE = "#2f3640"
VERMILION = "#c0392b"
FILL_BLUE = "#f3f5fc"
FILL_TEAL = "#f1f9f6"
FILL_RED = "#fdf3f2"


def draw_architecture(out_png: Path) -> None:
    mm = 1.0 / 25.4
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(183.0 * mm, 74.0 * mm), dpi=300)
    ax.set_xlim(0.0, 10.2)
    ax.set_ylim(0.0, 4.0)
    ax.axis("off")

    boxes = [
        (0.18, 1.48, 1.85, 1.08, "Pre-Registration &\nColumn Guard\n(context.toml, validate.py)", NAVY, FILL_BLUE),
        (2.45, 2.52, 2.25, 1.08, "Zero-Dependency\nCluster Adjudication\n(relate.py, scrutiny.py)", TEAL, FILL_TEAL),
        (5.15, 2.52, 2.25, 1.08, "Belief Closure &\nProposal Engine\n(belief.py, propose.py)", TEAL, FILL_TEAL),
        (7.85, 2.52, 2.15, 1.08, "Default Phosphor\nHTML & MCP Server\n(dashboard.py)", TEAL, FILL_TEAL),
        (2.45, 0.38, 2.25, 1.08, "Snakemake Store\nProvenance Check\n(grading.py)", NAVY, FILL_BLUE),
        (5.15, 0.38, 2.25, 1.08, "FAIR & PSDI-SHACL\nMetadata Emitters\n(croissant, psdi, rocrate)", VERMILION, FILL_RED),
        (7.85, 0.38, 2.15, 1.08, "Consumer Readback &\nToken Manuscripts\n(conform.py, publishing)", VERMILION, FILL_RED),
    ]
    for x, y, w, h, label, ec, fc in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.06,rounding_size=0.08",
                lw=0.9,
                ec=ec,
                fc=fc,
            )
        )
        ax.text(
            x + 0.5 * w,
            y + 0.5 * h,
            label,
            ha="center",
            va="center",
            fontsize=6.3,
            color=SLATE,
            linespacing=1.26,
        )

    arrows = [
        ((2.06, 2.25), (2.42, 2.95), TEAL),
        ((2.06, 1.75), (2.42, 1.02), NAVY),
        ((4.73, 3.06), (5.12, 3.06), TEAL),
        ((7.43, 3.06), (7.82, 3.06), TEAL),
        ((4.73, 0.92), (5.12, 0.92), VERMILION),
        ((7.43, 0.92), (7.82, 0.92), VERMILION),
        ((3.58, 2.49), (3.58, 1.49), NAVY),
    ]
    for start, end, col in arrows:
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=8,
                lw=0.85,
                color=col,
            )
        )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)

    out_png.with_suffix(".commentary.md").write_text(
        "# Figure commentary: Zero-dependency architecture and publishing pipeline of Claimcheck\n\n"
        "Conceptual software architecture schematic (`183 mm` wide, `300 dpi`) of the `claimcheck` Python package. "
        "Navy boxes represent pre-registration column validation (`context.toml`, `validate.py`) and Snakemake "
        "metadata-store provenance decoding (`grading.py`). "
        "Teal boxes along the upper branch represent pure-stdlib statistical interval adjudication and multiplicity "
        "adjustment (`relate.py`, `scrutiny.py`), closed-vocabulary belief caveat routing (`belief.py`, `propose.py`), "
        "and default phosphor-terminal HTML dashboards plus Model Context Protocol serving (`dashboard.py`, "
        "`mcp_server.py`). "
        "Vermilion boxes along the lower branch represent FAIR metadata emission (`croissant.py`, `dcat.py`, "
        "`psdi.py`, `graph.py`, `rocrate.py`) and consumer readback plus token-verified manuscript generation. "
        "No empirical points or error bars are plotted.\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arch-out", type=Path, required=True)
    args = ap.parse_args(argv)
    draw_architecture(args.arch_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
