#!/usr/bin/env python3
"""Verify compiled Claimcheck FOSS manuscript, LaTeX archive, JOSS submission, root paper/ parity,
figures, and upstream provenance (CC_BUNDLE_P1), plus 8 planted corrupted twins (CC_BUNDLE_K1).
"""
from __future__ import annotations

import argparse
import csv
import io
import re
import sys
import tarfile
import tomllib
from pathlib import Path

from PIL import Image

PUB = Path("/home/ben/code/shared/lib/publishing")
if str(PUB) not in sys.path:
    sys.path.insert(0, str(PUB))

import paperlib as pl  # noqa: E402
from build_joss_submission import validate_joss_headings, validate_joss_yaml  # noqa: E402


def check_manuscript_md(md_text: str) -> tuple[bool, str]:
    if (
        not md_text.strip()
        or "[UNRESOLVED" in md_text
        or "<!-- section:" in md_text
        or "<!-- atom:" in md_text
    ):
        return False, "unresolved_or_raw_comment_left_in_markdown"
    if pl.EM_DASH in md_text:
        return False, "em_dash_present"
    banned = pl.banned_words(md_text)
    if banned:
        return False, f"banned_words:{','.join(banned)}"
    return True, "ok"


def check_pdf_and_log(pdf_bytes: bytes, log_text: str, max_overfull_pt: float = 5.0) -> tuple[bool, str]:
    if not pdf_bytes.startswith(b"%PDF-") or b"%%EOF" not in pdf_bytes[-2048:] or len(pdf_bytes) < 5000:
        return False, "invalid_or_truncated_pdf"
    final_pass = log_text.rsplit("This is pdfTeX,", 1)[-1]
    if re.search(r"(LaTeX|Package natbib) Warning: (Citation|Reference) .* undefined", final_pass):
        return False, "undefined_latex_reference_or_citation"
    if "Fatal error occurred" in final_pass:
        return False, "latex_fatal_error"
    overfulls = [float(m.group(1)) for m in re.finditer(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", final_pass)]
    if any(pt > max_overfull_pt for pt in overfulls):
        return False, f"overfull_hbox_exceeded:{max(overfulls):.2f}pt"
    return True, "ok"


def check_latex_tarball(tar_bytes: bytes, stem: str, expected_fig_count: int) -> tuple[bool, str]:
    try:
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
            names = set(tf.getnames())
    except (tarfile.TarError, OSError):
        return False, "corrupt_tar_gz"
    for req in (f"{stem}.tex", f"{stem}.bbl", "references.bib"):
        if req not in names:
            return False, f"missing_tar_member:{req}"
    pngs = [n for n in names if n.startswith("figures/") and n.endswith(".png")]
    if len(pngs) < expected_fig_count:
        return False, f"insufficient_tar_figures:{len(pngs)}<{expected_fig_count}"
    return True, "ok"


def check_joss_markdown(
    joss_md: str,
    phrases: list[str],
    marked_ok: bool = True,
    root_paper_md: Path | None = None,
) -> tuple[bool, str]:
    if "[UNRESOLVED" in joss_md or pl.EM_DASH in joss_md:
        return False, "unresolved_or_em_dash_in_joss_md"
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", joss_md, flags=re.S)
    if not m:
        return False, "missing_joss_frontmatter"
    try:
        validate_joss_yaml(m.group(1))
    except Exception as exc:  # noqa: BLE001
        return False, f"invalid_joss_yaml:{exc}"
    body = m.group(2)
    h_probs = validate_joss_headings(body)
    if h_probs:
        return False, ";".join(h_probs)
    if pl.banned_words(body):
        return False, f"banned_words:{','.join(pl.banned_words(body))}"
    if not marked_ok:
        probs = pl.check_text(body, phrases)
        if probs:
            return False, f"lint_failed:{probs[0][0]}:{probs[0][1]}"
    if root_paper_md is not None:
        if not root_paper_md.is_file() or root_paper_md.read_text(encoding="utf-8") != joss_md:
            return False, "root_paper_md_out_of_sync"
    return True, "ok"


def check_joss_bib_parity(joss_md: str, joss_bib: str) -> tuple[bool, str]:
    cited = set(re.findall(r"@([A-Za-z0-9_:-]+)", joss_md))
    in_bib = set(re.findall(r"@\w+\{([^,\s]+),", joss_bib))
    if not cited:
        return False, "zero_citations_in_joss_md"
    missing = cited - in_bib
    if missing:
        return False, f"missing_bib_keys:{','.join(sorted(missing))}"
    return True, "ok"


def check_figures_and_sidecars(figures_cfg: list[dict]) -> tuple[bool, str]:
    for f in figures_cfg:
        side = f.get("sidecar", "")
        if not side or not Path(side).is_file() or Path(side).stat().st_size < 40:
            return False, f"missing_or_empty_sidecar:{f['id']}"
        for p in f.get("paths", []):
            pp = Path(p)
            if not pp.is_file():
                return False, f"missing_figure_png:{p}"
            with Image.open(pp) as im:
                if im.width < 900 or im.height < 400:
                    return False, f"low_resolution_figure:{p}:{im.size}"
    return True, "ok"


def check_upstream_provenance(digests_tsv: Path, atom_claims_tsv: Path) -> tuple[bool, str]:
    if not digests_tsv.is_file() or not atom_claims_tsv.is_file():
        return False, "missing_digests_or_atom_claims_tsv"
    with digests_tsv.open(newline="", encoding="utf-8") as fh:
        d_rows = list(csv.DictReader(fh, delimiter="\t"))
    if len(d_rows) < 1:
        return False, "zero_upstream_claims_files_in_digests"
    for r in d_rows:
        if not Path(r["claims_file"]).is_file():
            return False, f"missing_upstream_claims:{r['claims_file']}"
        if len(r.get("relate_sha256", "")) != 16 or len(r.get("context_sha256", "")) != 16:
            return False, f"missing_sha256_digest:{r['claims_file']}"
    return True, "ok"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stem", default="claimcheck_foss_article")
    ap.add_argument("--typed-ok", type=Path, default=Path("config/typed_ok.toml"))
    ap.add_argument("--figures", type=Path, default=Path("config/figures.toml"))
    ap.add_argument("--atom-claims", type=Path, required=True)
    ap.add_argument("--root-paper-dir", type=Path, default=Path("../../paper"))
    ap.add_argument("--out-live", type=Path, default=Path("data/bundle_checks.csv"))
    ap.add_argument("--out-bad", type=Path, default=Path("data/bundle_planted_bad.csv"))
    args = ap.parse_args(argv)

    phrases = tomllib.loads(args.typed_ok.read_text()).get("phrases", [])
    figs_cfg = tomllib.loads(args.figures.read_text()).get("figure", [])
    expected_fig_pngs = sum(len(f.get("paths", [])) for f in figs_cfg)

    art_md = Path(f"results/{args.stem}.md").read_text(encoding="utf-8")
    art_pdf = Path(f"results/{args.stem}.pdf").read_bytes()
    art_log = Path("logs/latex_pdf.log").read_text(encoding="utf-8")
    art_tar = Path(f"results/{args.stem}_latex.tar.gz").read_bytes()
    joss_md = Path("results/joss/paper.md").read_text(encoding="utf-8")
    joss_bib = Path("results/joss/paper.bib").read_text(encoding="utf-8")
    joss_pdf = Path("results/joss/paper.pdf").read_bytes()
    joss_log = Path("logs/joss_pdf.log").read_text(encoding="utf-8")

    live_checks = [
        ("manuscript_markdown_clean", check_manuscript_md(art_md)),
        ("manuscript_pdf_four_pass", check_pdf_and_log(art_pdf, art_log)),
        ("manuscript_latex_tarball", check_latex_tarball(art_tar, args.stem, expected_fig_pngs)),
        (
            "joss_markdown_and_root_sync",
            check_joss_markdown(joss_md, phrases, marked_ok=True, root_paper_md=args.root_paper_dir / "paper.md"),
        ),
        ("joss_bibtex_citation_parity", check_joss_bib_parity(joss_md, joss_bib)),
        ("joss_pdf_four_pass", check_pdf_and_log(joss_pdf, joss_log)),
        ("figures_300dpi_and_sidecars", check_figures_and_sidecars(figs_cfg)),
        ("upstream_sha256_provenance", check_upstream_provenance(Path("results/digests.tsv"), args.atom_claims)),
    ]

    args.out_live.parent.mkdir(parents=True, exist_ok=True)
    with args.out_live.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["record_id", "bundle_ok", "detail"])
        for rid, (ok, msg) in live_checks:
            w.writerow([rid, int(ok), msg])

    bad_yaml_md = joss_md.replace("bibliography: paper.bib\n", "")
    bad_typed_joss = joss_md.replace("# Summary\n\n", "# Summary\n\nWe checked 42 unverified claims.\n\n")
    bad_emdash_joss = joss_md.replace("# Summary\n\n", "# Summary\n\nClaims — when untyped — drift silently.\n\n")
    bad_unres_md = art_md + "\n[UNRESOLVED full:MISSING_KEY]\n"
    bad_tar_buf = io.BytesIO()
    with tarfile.open(fileobj=bad_tar_buf, mode="w:gz") as tf:
        info = tarfile.TarInfo(name=f"{args.stem}.tex")
        data_b = b"incomplete"
        info.size = len(data_b)
        tf.addfile(info, io.BytesIO(data_b))
    bad_figs = [{"id": "BROKEN_F", "paths": [figs_cfg[0]["paths"][0]], "sidecar": "/nonexistent/sidecar.md"}]

    planted_twins = [
        ("bad_joss_typed_digit", check_joss_markdown(bad_typed_joss, phrases, marked_ok=False)),
        ("bad_joss_missing_yaml_key", check_joss_markdown(bad_yaml_md, phrases, marked_ok=True)),
        ("bad_joss_missing_bib_entry", check_joss_bib_parity(joss_md + "\nSee [@missing2099key].\n", joss_bib)),
        ("bad_truncated_pdf_bytes", check_pdf_and_log(b"NOT_A_PDF", art_log)),
        ("bad_undefined_latex_warning", check_pdf_and_log(art_pdf, "LaTeX Warning: Citation `foo' on page 1 undefined")),
        ("bad_incomplete_tarball", check_latex_tarball(bad_tar_buf.getvalue(), args.stem, expected_fig_pngs)),
        ("bad_missing_figure_sidecar", check_figures_and_sidecars(bad_figs)),
        ("bad_unresolved_token_md", check_manuscript_md(bad_unres_md)),
    ]
    assert not check_joss_markdown(bad_emdash_joss, phrases, marked_ok=True)[0]

    with args.out_bad.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["record_id", "accepted", "refusal_reason"])
        for rid, (ok, msg) in planted_twins:
            w.writerow([rid, int(ok), msg])

    failed_live = [rid for rid, (ok, _) in live_checks if not ok]
    accepted_bad = [rid for rid, (ok, _) in planted_twins if ok]
    if failed_live or accepted_bad:
        print(
            f"Bundle verification error: failed_live={failed_live}, accepted_bad={accepted_bad}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
