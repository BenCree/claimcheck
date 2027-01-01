"""Every project gets a figure for each claim, because the rule `check_claims` draws them after the verdicts.

A figure that cannot be drawn must not cost a project its verdicts. On the canvas are only the axis labels, the numbers
on the axes and the key, and the caption is in `<id>.commentary.md` beside the picture.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from claimcheck import dashboard, figures, relate

REPO = Path(__file__).resolve().parents[1]
TOY = REPO / "examples" / "toy"
SMK = REPO / "claimcheck" / "workflow" / "claims.smk"


def test_the_results_that_ship_with_the_toy_are_what_the_code_gives():
    shipped = json.loads((TOY / "results" / "claims.json").read_text())["relationships"]
    now = json.loads(json.dumps(relate.check(TOY)["relationships"]))
    assert now == shipped, "run `snakemake -c1 --forceall` in examples/toy and commit what changes"


def test_relate_then_figures_lists_every_claim(tmp_path):
    pytest.importorskip("matplotlib")
    proj = tmp_path / "toy"
    shutil.copytree(TOY, proj, ignore=shutil.ignore_patterns("figures", "results"))
    env = {"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"}
    # The same two commands that the rule runs, in the same order.
    subprocess.run(
        [sys.executable, "-m", "claimcheck.relate", ".", "results/claims.json"],
        cwd=proj,
        env=env,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [sys.executable, "-m", "claimcheck.figures", ".", "figures/claims"],
        cwd=proj,
        env=env,
        check=True,
        capture_output=True,
    )
    ids = [r["id"] for r in json.loads((proj / "results" / "claims.json").read_text())["relationships"]]
    index = json.loads((proj / "figures" / "claims" / "index.json").read_text())
    assert ids and [r["id"] for r in index] == ids
    for i in ids:
        assert (proj / "figures" / "claims" / f"{i}.png").stat().st_size > 5000


@pytest.mark.parametrize("example", ["toy", "energy_vs_affinity"])
def test_figures_go_where_the_dashboard_looks_if_no_folder_is_named(tmp_path, example):
    """The claims of the second example have no id, so their figures are called `claim_1` and `claim_2`."""
    pytest.importorskip("matplotlib")
    proj = tmp_path / example
    shutil.copytree(REPO / "examples" / example, proj, ignore=shutil.ignore_patterns("figures"))
    assert relate.main([str(proj)]) == 0
    assert "python -m claimcheck.figures ." in dashboard.render(proj), "an empty panel names the command"
    assert figures.main([str(proj)]) == 0
    assert "no figure rendered" not in dashboard.render(proj)


def test_a_claim_without_an_id_does_not_get_the_figure_of_another_one(tmp_path):
    """Its figure is named after its place. If the first claim is taken out, the second one becomes `claim_1`. Only the
    text that `figures` writes shows this. A figure of the project's own, with its own text or none, is not doubted."""
    pytest.importorskip("matplotlib")
    proj = tmp_path / "p"
    shutil.copytree(REPO / "examples" / "energy_vs_affinity", proj, ignore=shutil.ignore_patterns("figures"))
    assert relate.main([str(proj)]) == 0 and figures.main([str(proj)]) == 0
    context = proj / "context.toml"
    head, _first, second = re.split(r"(?m)^(?=\[\[relationships\]\])", context.read_text())
    context.write_text(head + second)
    assert relate.main([str(proj)]) == 0
    assert "no figure rendered" in dashboard.render(proj) and "data:image/png" not in dashboard.render(proj)
    note = proj / "figures" / "claims" / "claim_1.commentary.md"
    note.write_text("Drawn by a rule of our own.")
    assert "Drawn by a rule of our own." in (page := dashboard.render(proj)) and "data:image/png" in page
    note.unlink()
    assert "no figure rendered" not in dashboard.render(proj)
    assert figures.main([str(proj)]) == 0 and "claim_1" in note.read_text()
    assert "no figure rendered" not in dashboard.render(proj)


def test_every_figure_build_draws_carries_no_words_but_its_axes_and_its_key(tmp_path, monkeypatch):
    """Three claims: one coloured by unit, one in a single colour, and one that could not be measured. That the search
    for other words can fail is shown in test_figures.py."""
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from _figproject import text_artists, write_project

    real_close, kept = plt.close, []
    monkeypatch.setattr(plt, "close", lambda fig=None: kept.append(fig))
    proj = tmp_path / "proj"
    write_project(proj)
    index = figures.build(proj, proj / "figures" / "claims")
    assert len(kept) == len(index) == 3
    for fig, row in zip(kept, index, strict=True):
        fig.canvas.draw()
        seen = text_artists(fig)
        assert seen["extra"] == [], f"{row['id']}: {seen['extra']}"
        assert seen["allowed"], f"{row['id']}: the auditor sees no text at all, so the empty list above proves nothing"
        note = (proj / row["commentary"]).read_text()
        assert "The canvas: x axis " in note and f"# {row['id']}" in note
        assert ("No error bars are drawn" in note) is (row["n_points"] > 0)
        real_close(fig)


def test_without_matplotlib_figures_warns_and_exits_zero(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "matplotlib", None)  # makes `import matplotlib` raise ImportError
    assert figures.main([str(tmp_path), str(tmp_path / "figures" / "claims")]) == 0
    err = capsys.readouterr().err
    assert "WARNING" in err and "matplotlib" in err and "verdicts are unaffected" in err
    assert not (tmp_path / "figures").exists()


def test_the_shared_rule_runs_figures_but_does_not_declare_the_directory():
    text = SMK.read_text()
    rule = text[text.index("rule check_claims:") : text.index("rule belief:")]
    assert "claimcheck.relate" in rule and "claimcheck.figures . figures/claims" in rule
    assert '"results/claims.json",' in rule
    # A project may have a rule of its own that draws the figures, and Snakemake refuses two rules with one output.
    outputs = rule[rule.index("output:") : rule.index("shell:")]
    assert "figures" not in outputs.replace("# ", "#").split("#")[0]
    # A failing figure step prints a warning and cannot fail the verdicts.
    assert "claimcheck.figures . figures/claims || " in rule


def test_the_screening_methods_each_get_a_figure(tmp_path):
    """One claim for each of three ways to judge a ranking of compounds, and a `bedroc` claim without its `alpha`.

    That one is a mistake, so `relate` ends with 1 and there is no estimate to draw.
    """
    pytest.importorskip("matplotlib")
    import random

    from claimcheck import figures
    from claimcheck.relate import main as relate_main

    rng = random.Random(3)
    rows = [(f"c{i}", int(i < 9), rng.gauss(2.0 * (i < 9), 1.0)) for i in range(150)]
    cut = sorted((s for _, _, s in rows), reverse=True)[19]
    lines = ["compound,is_hit,score,in_top20"] + [f"{c},{h},{s:.6f},{int(s >= cut)}" for c, h, s in rows]
    (tmp_path / "d.csv").write_text("\n".join(lines) + "\n")
    variables = "".join(
        f'[[variables]]\ndataset = "d"\nname = "{n}"\nunit = "1"\n\n' for n in ("is_hit", "score", "in_top20")
    )
    head = '[[relationships]]\nx = "d.is_hit"\nresampling_unit = "compound"\n'
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "s"\n\n[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\n\n'
        + variables
        + head
        + 'id = "auc"\ny = "d.score"\nkind = "correlation"\nmethod = "roc_auc"\nclaimed_range = [0.5, 1.0]\n\n'
        + head
        + 'id = "bedroc20"\ny = "d.score"\nkind = "correlation"\nmethod = "bedroc"\nalpha = 20\nclaimed_range = [0.0, 1.0]\n\n'
        + head
        + 'id = "bedroc_no_alpha"\ny = "d.score"\nkind = "correlation"\nmethod = "bedroc"\nclaimed_range = [0.0, 1.0]\n\n'
        + head
        + 'id = "top20"\ny = "d.in_top20"\nkind = "value"\nmethod = "topn_recovery"\nclaimed_range = [0.0, 1.0]\n'
    )
    assert relate_main([str(tmp_path), str(tmp_path / "results" / "claims.json")]) == 1
    verdicts = {r["id"]: r for r in json.loads((tmp_path / "results" / "claims.json").read_text())["relationships"]}
    assert verdicts["bedroc_no_alpha"]["verdict"] == "unverifiable" and verdicts["top20"]["n_shortlist"] == 20
    assert verdicts["bedroc20"]["alpha"] == 20.0 and verdicts["top20"]["n_actives"] == 9
    index = figures.build(tmp_path, tmp_path / "figures" / "claims")
    assert [r["id"] for r in index] == ["auc", "bedroc20", "bedroc_no_alpha", "top20"]
    for r in index:
        assert (tmp_path / "figures" / "claims" / f"{r['id']}.png").stat().st_size > 5000
    for cid in ("bedroc20", "top20"):
        assert figures.result_line(verdicts[cid]).strip()
        print(figures.result_line(verdicts[cid])[:400])
    # The caption must not call every interval a bootstrap. The one of `topn_recovery` is the exact interval of Clopper
    # and Pearson, and a claim without an estimate has none.
    top20 = (tmp_path / "figures" / "claims" / "top20.commentary.md").read_text()
    none = (tmp_path / "figures" / "claims" / "bedroc_no_alpha.commentary.md").read_text()
    assert "No error bars are drawn, because the interval belongs to the claim and not to a point." in top20
    assert "a shaded band for the 95% Clopper-Pearson interval" in top20
    assert "No error bars are drawn, and the claim has no interval." in none
    for text in (top20, none):
        assert "bootstrap" not in text and "?" not in text
