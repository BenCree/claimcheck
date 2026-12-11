#!/usr/bin/env python3
"""Render and lint the Claimcheck JOSS submission bundle from the shared Claimcheck token dictionary."""
from __future__ import annotations

import argparse
import csv
import re
import sys
import tomllib
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import yaml

PUB = Path("/home/ben/code/shared/lib/publishing")
if str(PUB) not in sys.path:
    sys.path.insert(0, str(PUB))

import paperlib as pl  # noqa: E402
import texlib as tl  # noqa: E402

REQUIRED_JOSS_YAML = ("title", "tags", "authors", "affiliations", "date", "bibliography")
REQUIRED_JOSS_SECTIONS = (
    "Summary",
    "Statement of need",
    "State of the field",
    "Software design and mathematics",
    "Empirical validation",
    "AI usage disclosure",
    "References",
)
JOSS_TOKEN = re.compile(r"\{\{(\w+):([^{}]*)\}\}")


def split_yaml_frontmatter(raw: str) -> tuple[str, str]:
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, flags=re.S)
    if not m:
        raise ValueError("Missing JOSS YAML frontmatter delimited by ---")
    return m.group(1), m.group(2)


def validate_joss_yaml(yaml_text: str) -> dict:
    meta = yaml.safe_load(yaml_text)
    if not isinstance(meta, dict):
        raise ValueError("JOSS YAML frontmatter did not parse to a mapping")
    for req in REQUIRED_JOSS_YAML:
        if req not in meta or not meta[req]:
            raise ValueError(f"Missing required JOSS YAML field: {req}")
    if meta["bibliography"] != "paper.bib":
        raise ValueError(f"JOSS bibliography must be 'paper.bib', got {meta['bibliography']!r}")
    if not isinstance(meta["tags"], list) or len(meta["tags"]) < 3:
        raise ValueError("JOSS tags must be a list of at least 3 keywords")
    if not isinstance(meta["authors"], list) or not all(
        "name" in a and "affiliation" in a for a in meta["authors"]
    ):
        raise ValueError("JOSS authors must list name and affiliation")
    if not isinstance(meta["affiliations"], list) or not all(
        "name" in a and "index" in a for a in meta["affiliations"]
    ):
        raise ValueError("JOSS affiliations must list name and index")
    return meta


def validate_joss_headings(md_body: str) -> list[str]:
    headings = [m.group(1).strip() for m in re.finditer(r"^#\s+(.+)$", md_body, flags=re.M)]
    return [f"missing_joss_heading:{req}" for req in REQUIRED_JOSS_SECTIONS if req not in headings]


def compose_joss_figure_png(f_spec: dict, dst_png: Path) -> None:
    paths = [Path(p) for p in f_spec["paths"]]
    dst_png.parent.mkdir(parents=True, exist_ok=True)
    if len(paths) == 1:
        with Image.open(paths[0]) as im:
            im.convert("RGB").save(dst_png, format="PNG", dpi=(300, 300))
        return

    imgs = [Image.open(p).convert("RGB") for p in paths]
    target_h = min(im.height for im in imgs)
    resized = [
        im.resize((int(round(im.width * (target_h / max(1, im.height)))), target_h), Image.Resampling.LANCZOS)
        for im in imgs
    ]
    pad_top, gap = 48, 36
    tot_w = sum(im.width for im in resized) + gap * (len(resized) - 1)
    canvas = Image.new("RGB", (tot_w, target_h + pad_top), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 34)
    except OSError:
        font = ImageFont.load_default()
    x_off = 0
    for idx, im in enumerate(resized):
        draw.text((x_off + 6, 4), chr(ord("a") + idx), fill=(0, 0, 0), font=font)
        canvas.paste(im, (x_off, pad_top))
        x_off += im.width + gap
    canvas.save(dst_png, format="PNG", dpi=(300, 300))


def number_joss_figures(tmpl: str) -> dict[str, int]:
    order: dict[str, int] = {}
    for m in re.finditer(r"\{\{joss_figure:(\w+)\}\}", tmpl):
        fid = m.group(1)
        if fid not in order:
            order[fid] = len(order) + 1
    return order


def render_joss_markdown(
    tmpl: str,
    ctx: dict,
    fig_nums: dict[str, int],
    records: list[dict],
    problems: list[tuple],
) -> tuple[str, list[str]]:
    cited: list[str] = []

    def sub(m: re.Match) -> str:
        kind, arg = m.group(1), m.group(2).strip()
        if kind == "cite":
            keys = [x.strip() for x in arg.split(";") if x.strip()]
            for k in keys:
                if k not in ctx["bib"]:
                    problems.append(("token", f"{{{{cite:{arg}}}}}", f"citation key {k} not in bibliography"))
                    return f"[UNRESOLVED cite:{k}]"
                if k not in cited:
                    cited.append(k)
            val = "[" + "; ".join(f"@{k}" for k in keys) + "]"
            records.append({
                "token": f"cite:{arg}",
                "kind": "cite",
                "key": arg,
                "value": val,
                "source": "bib",
                "resolved": 1,
            })
            return pl.mark(val)
        if kind == "joss_fig":
            if arg not in fig_nums:
                problems.append(("token", f"{{{{joss_fig:{arg}}}}}", f"JOSS figure {arg} not placed"))
                return f"[UNRESOLVED joss_fig:{arg}]"
            val = f"Figure {fig_nums[arg]}"
            records.append({
                "token": f"joss_fig:{arg}",
                "kind": kind,
                "key": arg,
                "value": val,
                "source": "figures.toml",
                "resolved": 1,
            })
            return pl.mark(val)
        if kind == "joss_figure":
            if arg not in fig_nums or arg not in ctx["figures"]:
                problems.append(("token", f"{{{{joss_figure:{arg}}}}}", f"unknown JOSS figure {arg}"))
                return f"[UNRESOLVED joss_figure:{arg}]"
            f_spec = ctx["figures"][arg]
            f_num = fig_nums[arg]
            leg_rendered, leg_cited = render_joss_markdown(f_spec["legend"], ctx, fig_nums, records, problems)
            for ck in leg_cited:
                if ck not in cited:
                    cited.append(ck)
            title_rendered, _ = render_joss_markdown(f_spec["title"], ctx, fig_nums, records, problems)
            lbl = pl.mark(f"Figure {f_num}")
            return f"![{lbl}: **{title_rendered}** {leg_rendered}](figures/{arg}.png)"
        try:
            return pl.token_value(kind, arg, ctx, records, problems)
        except pl.TokenError as exc:
            problems.append(("token", f"{{{{{kind}:{arg}}}}}", str(exc)))
            return f"[UNRESOLVED {kind}:{arg}]"

    out = JOSS_TOKEN.sub(sub, tmpl)
    if JOSS_TOKEN.search(out):
        out = JOSS_TOKEN.sub(sub, out)
    return out, cited


def _md_inline_to_tex(text: str) -> str:
    pattern = re.compile(r"(\$[^$]+\$|`[^`]+`|\*\*[^*]+\*\*|(?<!\*)\*[^*]+\*(?!\*))")
    out: list[str] = []
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            out.append(tl.escape_tex(text[pos : m.start()]))
        tok = m.group(0)
        if tok.startswith("$") and tok.endswith("$"):
            math_inner = (
                tok[1:-1]
                .replace("Å³", r"\text{\AA}^3")
                .replace("Å²", r"\text{\AA}^2")
                .replace("Å", r"\text{\AA}")
                .replace("·", r"\cdot ")
            )
            out.append("$" + math_inner + "$")
        elif tok.startswith("`") and tok.endswith("`"):
            escaped_code = tl.escape_tex(tok[1:-1]).replace("--", "{-}{-}")
            escaped_code = (
                escaped_code.replace(r"\_", r"\_\allowbreak{}")
                .replace("/", r"/\allowbreak{}")
                .replace(".", r".\allowbreak{}")
            )
            out.append(r"\texttt{" + escaped_code + "}")
        elif tok.startswith("**") and tok.endswith("**"):
            out.append(r"\textbf{" + _md_inline_to_tex(tok[2:-2]) + "}")
        else:
            out.append(r"\textit{" + tl.escape_tex(tok[1:-1]) + "}")
        pos = m.end()
    if pos < len(text):
        out.append(tl.escape_tex(text[pos:]))
    return "".join(out)


def render_joss_tex_body(tmpl_body: str, ctx: dict, cited: list[str]) -> str:
    c_open, c_close = "@@RAWTEX[[", "]]RAWTEX@@"

    def sub_tex(m: re.Match) -> str:
        kind, arg = m.group(1), m.group(2).strip()
        if kind == "cite":
            keys = [x.strip() for x in arg.split(";") if x.strip()]
            for k in keys:
                if k not in cited:
                    cited.append(k)
            return f"{c_open}\\citep{{{','.join(keys)}}}{c_close}"
        if kind == "joss_fig":
            return f"{c_open}Figure~\\ref{{fig:{arg}}}{c_close}"
        if kind == "joss_figure":
            return f"@@JOSS_FIG:{arg}@@"
        if kind == "c":
            return ctx["constants"][arg]["value"]
        if kind == "vw":
            return arg
        return pl.claim_token(kind, arg, ctx)

    expanded = JOSS_TOKEN.sub(sub_tex, tmpl_body)
    if JOSS_TOKEN.search(expanded):
        expanded = JOSS_TOKEN.sub(sub_tex, expanded)

    def fmt_chunk(s: str) -> str:
        parts = re.split(f"({re.escape(c_open)}.*?{re.escape(c_close)})", s, flags=re.S)
        acc = []
        for p in parts:
            if p.startswith(c_open) and p.endswith(c_close):
                acc.append(p[len(c_open) : -len(c_close)])
            else:
                acc.append(_md_inline_to_tex(p))
        return "".join(acc)

    blocks_out: list[str] = []
    for raw_block in re.split(r"\n\s*\n", expanded.strip()):
        blk = raw_block.strip()
        if not blk:
            continue
        if blk.startswith("# "):
            sec_name = blk[2:].strip()
            if sec_name == "References":
                continue
            blocks_out.append(rf"\section*{{{fmt_chunk(sec_name)}}}")
            continue
        if blk.startswith("@@JOSS_FIG:") and blk.endswith("@@"):
            fid = blk[len("@@JOSS_FIG:") : -2]
            f_spec = ctx["figures"][fid]
            t_str = JOSS_TOKEN.sub(sub_tex, f_spec["title"])
            l_str = JOSS_TOKEN.sub(sub_tex, f_spec["legend"])
            blocks_out.append(
                "\n".join([
                    r"\begin{figure}[htbp]",
                    r"\centering",
                    rf"\includegraphics[width=0.95\textwidth,height=0.40\textheight,keepaspectratio]{{figures/{fid}.png}}",
                    rf"\caption{{\textbf{{{fmt_chunk(t_str)}}} {fmt_chunk(l_str)}}}",
                    rf"\label{{fig:{fid}}}",
                    r"\end{figure}",
                ])
            )
            continue
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if all(ln.startswith("|") for ln in lines) and len(lines) >= 3:
            headers = [fmt_chunk(c.strip()) for c in lines[0].strip("|").split("|")]
            rows = [[fmt_chunk(c.strip()) for c in ln.strip("|").split("|")] for ln in lines[2:]]
            ncol = len(headers)
            col_spec = (
                r"l*{5}{>{\raggedright\arraybackslash\hspace{0pt}}p{0.142\textwidth}}"
                if ncol == 6
                else ("l" * ncol)
            )
            t_lines = [
                r"\begin{table}[htbp]",
                r"\centering",
                r"\caption{Feature comparison across validation, workflow, and dataset metadata packages.}",
                r"\vspace{3pt}",
                r"{\footnotesize\setlength{\tabcolsep}{3.5pt}",
                rf"\begin{{tabular}}{{{col_spec}}}",
                r"\toprule",
                " & ".join(rf"\textbf{{{h}}}" for h in headers) + r" \\",
                r"\midrule",
            ]
            for r in rows:
                t_lines.append(" & ".join((r + [""] * ncol)[:ncol]) + r" \\")
            t_lines += [r"\bottomrule", r"\end{tabular}", "}", r"\end{table}"]
            blocks_out.append("\n".join(t_lines))
            continue
        if all(ln.startswith("- ") for ln in lines):
            items = [r"  \item " + fmt_chunk(ln[2:].strip()) for ln in lines]
            blocks_out.append(
                "\\begin{itemize}\n\\setlength{\\itemsep}{2pt}\n" + "\n".join(items) + "\n\\end{itemize}"
            )
            continue
        blocks_out.append(fmt_chunk(" ".join(lines)))

    return "\n\n".join(blocks_out)


def lint_and_render_joss(
    tmpl_text: str,
    ctx: dict,
    phrases: list[str],
) -> tuple[dict, str, str, list[str], list[dict], list[tuple]]:
    records: list[dict] = []
    problems: list[tuple] = []

    raw_yaml, raw_body = split_yaml_frontmatter(tmpl_text)
    fig_nums = number_joss_figures(raw_body)
    rendered_yaml, _ = render_joss_markdown(raw_yaml, ctx, fig_nums, records, problems)
    clean_yaml = rendered_yaml.replace(pl.MARK_OPEN, "").replace(pl.MARK_CLOSE, "")

    try:
        meta = validate_joss_yaml(clean_yaml)
    except Exception as exc:  # noqa: BLE001
        meta = {}
        problems.append(("joss_yaml", "frontmatter", str(exc)))

    for h_prob in validate_joss_headings(raw_body):
        problems.append(("joss_heading", h_prob, "Missing required JOSS section heading"))

    rendered_body, cited = render_joss_markdown(raw_body, ctx, fig_nums, records, problems)
    problems.extend(pl.check_text(rendered_body.replace("`", ""), phrases))
    problems.extend(pl.posthoc_unmarked(raw_body, ctx["keys"], ctx["index"]))

    clean_body = rendered_body.replace(pl.MARK_OPEN, "").replace(pl.MARK_CLOSE, "")
    body_no_figs = re.sub(r"!\[.*?\]\([^)]*\)", " ", clean_body, flags=re.S)
    if ") (" in body_no_figs:
        problems.append(("two_brackets", ") (", "two bracket groups in a row (style rule R7)"))
    for sent in pl.sentences(body_no_figs):
        if "|" in sent:
            continue
        prose = re.sub(r"\([^)]*\)", "", sent)
        prose = re.sub(r"\[@[^\]]+\]", "", prose)
        prose = re.sub(r"\$[^$]+\$", "MATH", prose)
        n_w = len(prose.split())
        if n_w > 25:
            problems.append(("long_sentence", f"{n_w}w", sent[:90]))

    word_total = pl.count_words(clean_body)
    if not (600 <= word_total <= 2200):
        problems.append(("joss_word_budget", str(word_total), "JOSS paper body must stay within 600..2200 words"))

    full_md = f"---\n{clean_yaml.strip()}\n---\n\n{clean_body.strip()}\n"
    return meta, full_md, raw_body, cited, records, problems


def build_joss_tex_document(meta: dict, body_tex: str) -> str:
    title_tex = tl.escape_tex(str(meta.get("title", "claimcheck")))
    authors = ", ".join(tl.escape_tex(a["name"]) for a in meta.get("authors", []))
    affils = "; ".join(
        f"{tl.escape_tex(str(a['index']))}: {tl.escape_tex(a['name'])}"
        for a in meta.get("affiliations", [])
    )
    date_tex = tl.escape_tex(str(meta.get("date", "")))
    tags_tex = ", ".join(tl.escape_tex(str(t)) for t in meta.get("tags", []))

    return rf"""\documentclass[10pt,a4paper]{{article}}
\usepackage[utf8]{{inputenc}}
\usepackage[T1]{{fontenc}}
\usepackage{{lmodern}}
\usepackage{{microtype}}
\usepackage[top=2.0cm,bottom=2.1cm,left=2.2cm,right=2.2cm]{{geometry}}
\usepackage{{amsmath,amssymb}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{array}}
\usepackage{{xcolor}}
\usepackage[numbers,sort&compress]{{natbib}}
\usepackage{{caption}}
\captionsetup[figure]{{name=Figure,labelfont=bf,font=small}}
\captionsetup[table]{{name=Table,labelfont=bf,font=small}}
\PassOptionsToPackage{{hyphens}}{{url}}
\usepackage[colorlinks=true,linkcolor=blue!55!black,citecolor=blue!55!black,urlcolor=blue!55!black]{{hyperref}}

\definecolor{{jossnavy}}{{HTML}}{{111987}}
\setlength{{\parskip}}{{4pt}}
\setlength{{\parindent}}{{0pt}}
\emergencystretch=1.5em

\begin{{document}}
{{\color{{jossnavy}}\rule{{\textwidth}}{{2pt}}}}\\[4pt]
{{\footnotesize\sffamily\bfseries\color{{jossnavy}} JOURNAL OF OPEN SOURCE SOFTWARE $\cdot$ SUBMISSION DRAFT}}\hfill{{\footnotesize\sffamily {date_tex}}}\\[6pt]
{{\raggedright\LARGE\bfseries {title_tex}\par}}\vspace{{6pt}}
{{\normalsize\bfseries {authors}}}\\[2pt]
{{\small\itshape {affils}}}\\[4pt]
{{\footnotesize\sffamily\textbf{{Tags:}} {tags_tex}}}\\[4pt]
{{\color{{jossnavy}}\rule{{\textwidth}}{{0.8pt}}}}\\[6pt]

{body_tex}

\bibliographystyle{{unsrtnat}}
\bibliography{{paper}}
\end{{document}}
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--template", type=Path, default=Path("templates/joss_paper.md.tmpl"))
    ap.add_argument("--claims-keys", type=Path, default=Path("config/claims.toml"))
    ap.add_argument("--constants", type=Path, default=Path("config/constants.toml"))
    ap.add_argument("--typed-ok", type=Path, default=Path("config/typed_ok.toml"))
    ap.add_argument("--figures", type=Path, default=Path("config/figures.toml"))
    ap.add_argument("--atom-claims", type=Path, required=True)
    ap.add_argument("--bib", type=Path, default=Path("config/references_master.bib"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/joss"))
    args = ap.parse_args(argv)

    consts = {
        k: v
        for k, v in tomllib.loads(args.constants.read_text()).items()
        if isinstance(v, dict) and "value" in v
    }
    figs = {f["id"]: f for f in tomllib.loads(args.figures.read_text()).get("figure", [])}
    phrases = tomllib.loads(args.typed_ok.read_text()).get("phrases", []) if args.typed_ok.exists() else []
    raw_bib = args.bib.read_text()

    ctx = {
        "keys": pl.load_keys(args.claims_keys),
        "index": pl.load_index(args.atom_claims),
        "claims": pl.Claims(),
        "constants": consts,
        "figures": figs,
        "bib": pl.parse_bib(raw_bib),
        "labels": {},
        "repro": "",
    }

    tmpl_text = args.template.read_text()
    meta, full_md, raw_body, cited, records, problems = lint_and_render_joss(tmpl_text, ctx, phrases)
    if problems:
        for kind, item, msg in problems:
            print(f"JOSS PROBLEM [{kind}] {item}: {msg}", file=sys.stderr)
        return 1

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_nums = number_joss_figures(raw_body)
    for fid in fig_nums:
        compose_joss_figure_png(figs[fid], out_dir / "figures" / f"{fid}.png")

    cited_tex = list(cited)
    body_tex = render_joss_tex_body(raw_body, ctx, cited_tex)
    tex_doc = build_joss_tex_document(meta, body_tex)

    (out_dir / "paper.md").write_text(full_md, encoding="utf-8")
    (out_dir / "paper.bib").write_text(tl.build_clean_bib(raw_bib, cited_tex), encoding="utf-8")
    (out_dir / "paper.tex").write_text(tex_doc, encoding="utf-8")

    with (out_dir / "joss_tokens.tsv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["token", "kind", "key", "value", "source", "resolved"],
            delimiter="\t",
        )
        w.writeheader()
        w.writerows(records)

    print(
        f"JOSS bundle built cleanly: {len(records)} tokens, "
        f"{len(cited_tex)} cited references, {len(fig_nums)} figures"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
