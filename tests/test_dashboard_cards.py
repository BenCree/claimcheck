"""What a claim's card says about the verdict: its strength, its warnings, and a broken [belief].

The verdicts come from the real pipeline on a small table and the page from a real request, because a page can leave
out part of a file that is right.
"""

from __future__ import annotations

import html
import json
import re
import shlex
from pathlib import Path

from _dash import claims_doc, no_llm_env, project, serving

from claimcheck import dashboard as D
from claimcheck import propose, relate
from claimcheck import workflow as W


def _claim(cid: str, target: str) -> str:
    return (
        f'\n[[relationships]]\nid = "{cid}"\nx = "rolls.face"\ny = "rolls.face"\n'
        f'kind = "value"\nmethod = "mean"\n{target}\nresampling_unit = "session"\n'
    )


def _adjudicated(root: Path, claims: str, tail: str = "") -> dict:
    """Write `claims` over the default one, run the pipeline, return claims.json."""
    project(root)
    head = (root / "context.toml").read_text().split("[[relationships]]")[0]
    (root / "context.toml").write_text(head + claims + tail)
    rows = "".join(f"S{i},{5 + i % 2}\n" for i in range(20))
    (root / "data" / "rolls.csv").write_text("session,face\n" + rows)
    out = W.run_pipeline(root, force_fallback=True)
    assert out["ok"], out["error_summary"]
    return json.loads((root / "results" / "claims.json").read_text())


def _cards(page: str) -> dict[str, str]:
    """The text that a reader sees on each card, by the name of its claim."""
    out = {}
    for part in re.split(r"(?=<section class='card')", page):
        m = re.match(r"<section class='card' id='claim-([^']+)'>", part)
        if m:
            body = part.split("</section>")[0]
            out[m.group(1)] = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", body)).split())
    return out


def _header(page: str) -> str:
    m = re.search(r"<div class='meta'>(.*?)</div>", page, re.S)
    assert m is not None
    return " ".join(re.sub(r"<[^>]+>", " ", m.group(1)).split())


# ── what "agrees" means for a point claim ────────────────────────────────────


def test_a_point_claim_is_not_contradicted_and_a_range_is_supported(tmp_path):
    """An interval that contains the claimed value also contains other values, so it cannot
    support that one. An interval that lies inside a claimed range does support the range."""
    doc = _adjudicated(
        tmp_path / "p",
        _claim("POINT", "claimed = 5.4")
        + _claim("ZONE", "claimed_range = [5.0, 6.0]")
        + _claim("WRONG", "claimed = 3.5"),
    )
    rows = {r["id"]: r for r in doc["relationships"]}
    assert [rows[k]["verdict"] for k in ("POINT", "ZONE", "WRONG")] == ["agrees", "agrees", "refuted"]

    with serving(tmp_path / "p") as c:
        cards = _cards(c.get("/").text)
    assert "not contradicted" in cards["POINT"] and "supported" not in cards["POINT"].lower()
    assert "-> supported" in cards["ZONE"] and "not contradicted" not in cards["ZONE"]
    assert "-> refuted" in cards["WRONG"] and "not contradicted" not in cards["WRONG"]


def test_a_claim_without_an_interval_gives_the_checkers_reason(tmp_path):
    """The card gives the reason of the checker. Here some rows do not name their session, and a reader who was told to
    collect more sessions would look in the wrong place."""
    root = project(tmp_path / "p")
    (root / "data" / "rolls.csv").write_text(
        "session,face\n" + "".join(f"{f'S{i}' if i > 3 else ''},{5 + i % 2}\n" for i in range(20))
    )
    ruling = D._plain_ruling(relate.check(root)["relationships"][0])
    assert "4 of 20 usable row(s) have no 'session' label" in ruling and "independent" not in ruling


def test_a_claim_without_a_source_shows_its_columns_in_the_order_that_relate_prints():
    assert D._claim_statement({"x": "runs.score", "y": "runs.energy"}) == "runs.score ~ runs.energy"


def test_a_wide_interval_asks_for_units_and_names_them_if_the_claim_does():
    row = {"verdict": "unverifiable", "ci_lo": 0.1, "ci_hi": 0.9, "why": "the interval is too wide"}
    assert D._plain_ruling(row).endswith("-> collect more independent units")
    assert D._plain_ruling(row | {"resampling_unit": "batch"}).endswith("independent units (batch)")


def test_a_pooled_sd_without_an_interval_gives_the_reason_and_the_failed_criteria():
    row = {
        "method": "pooled_sd",
        "verdict": "unverifiable",
        "why": "fewer than 3 independent units",
        "pool_criteria": {"fmax": {"result": "fail"}, "protocol": {"result": "fail", "n_distinct": 2}},
    }
    assert D._plain_ruling(row) == "No 95% CI could be computed -> fewer than 3 independent units"
    box = D._render_ci_box(row)
    assert box.count(">FAIL<") == 2 and "UNCONFIRMED" not in box and "deterministic" not in box


def test_a_pass_that_confirms_nothing_is_amber_in_the_table_and_on_the_card():
    row = {"method": "pool_check", "verdict": "agrees", "pool_criteria": {"fmax": {"result": "pass"}}}
    for informative, colour in ((True, "#2be86b"), (False, "#fab219")):
        row["pool_criteria"]["fmax"]["informative"] = informative
        for svg in (D._render_mini_ci_svg(row), D._render_pool_check_svg(row)):
            assert re.findall(r"<circle [^>]*fill='([^']+)'", svg)[0] == colour


def test_a_pool_check_that_was_not_computed_shows_the_reason():
    """There are no criteria to draw, for example because a column has no unit."""
    row = {"method": "pool_check", "verdict": "unverifiable", "why": "no unit declared for dG"}
    assert "no unit declared for dG" in D._render_ci_box(row) and "POOL CHECK" not in D._render_ci_box(row)
    assert D._plain_ruling(row) == "No 95% CI could be computed -> no unit declared for dG"
    assert "POOL CHECK" in D._render_ci_box(row | {"pool_criteria": {"fmax": {"result": "pass"}}})


def test_a_tick_keeps_two_decimals():
    ticks = {
        12.34: "12.34",
        123.45: "123.45",
        999.99: "999.99",
        0.25: "0.25",
        2.0: "2",
        120.0: "120",
        12.345: "12.345",
    }
    assert {value: D._fmt_tick(value) for value in ticks} == ticks


def test_the_counts_in_the_header_are_text(tmp_path):
    """The results file may come from somebody else. Read as HTML, it could press the page's own buttons."""
    page = _page_with(
        tmp_path, "p", verdicts={k: "<img src=x onerror=run()>" for k in ("agrees", "refuted", "unverifiable")}
    )
    assert "<img src=x" not in re.sub(r"<script>.*?</script>", "", page, flags=re.S)


def test_the_guide_panel_uses_the_same_words(tmp_path):
    page = D.render(project(tmp_path / "p", claims={"project": "empty", "relationships": []}))
    guide = page[page.index("How Claimcheck Works") : page.index("RED DOT")]
    assert "NOT CONTRADICTED" in guide
    assert "RIGHT" not in guide
    assert "Dice" not in page, "only the tutorial has dice"
    assert re.search(r"zone is supported", guide), "a range that holds is still supported"


def test_the_part_about_the_assistant_is_the_last_on_every_page(tmp_path):
    for name, claims, first in (("full", None, "sec-claims"), ("empty", {"relationships": []}, "sec-empty")):
        page = D.render(project(tmp_path / name, claims=claims))
        assert page.index(f"id='{first}'") < page.index("id='sec-mcp'") == page.rindex("<h2") + len("<h2 ")


def test_a_saved_page_says_which_words_of_its_commands_to_replace(tmp_path, monkeypatch):
    root = project(tmp_path / "p")
    saved, live = D.render(root), D.render(root, inline_figures=False)
    assert "PYTHONPATH" not in saved
    assert "Replace <code>p</code> with the full path of the project folder" in saved
    assert "PYTHONPATH" in live and "Replace <code>" not in live
    # An installed claimcheck is found without its folder, unless it is one that PYTHONPATH leads to.
    monkeypatch.setattr(D, "checkout", lambda: None)
    monkeypatch.setenv("PYTHONPATH", "/apps/site-packages")
    assert "--env PYTHONPATH=/apps/site-packages" in D.render(root, inline_figures=False)
    monkeypatch.delenv("PYTHONPATH")
    live = D.render(root, inline_figures=False)
    assert "PYTHONPATH" not in live and "Replace <code>" not in live


def test_the_command_under_an_open_question_answers_it(tmp_path):
    root = project(tmp_path / "p")
    commands = re.findall(r"run <code>python -m claimcheck.propose \. (--answer .*?)</code>", D.render(root))
    assert commands
    for command in commands:
        assert propose.main([str(root), *shlex.split(html.unescape(command))]) == 0
    assert "No answer yet" not in D.render(root)


def test_figures_are_called_simulation_figures_only_with_stages(tmp_path):
    root = project(tmp_path / "p")
    (root / "figures").mkdir()
    (root / "figures" / "plot.png").write_bytes(b"")
    assert ">Figures, Results &amp; Descriptions</h2>" in D.render(root)
    (root / "stages.toml").write_text('[[stages]]\nid = "s"\ntotal_tasks = 1\n')
    assert ">Simulation Figures, Results &amp; Descriptions</h2>" in D.render(root)


# ── scrutiny warnings ────────────────────────────────────────────────────────


def test_a_scrutiny_warning_is_on_its_claims_card_and_in_the_header(tmp_path):
    """Without it the page shows a plain verdict for a claim that cannot be read at face value."""
    root = tmp_path / "p"
    doc = _adjudicated(root, _claim("FAIR_CONTROL", "claimed = 3.5") + _claim("PLAIN", "claimed = 3.5"))
    warned = {(w["claim"], w["code"]) for w in doc["warnings"]}
    assert warned == {("FAIR_CONTROL", "refuted_control")}, doc["warnings"]

    with serving(root) as c:
        page = c.get("/").text
    cards = _cards(page)
    assert "refuted control" in cards["FAIR_CONTROL"].lower()
    assert " ".join(doc["warnings"][0]["why"].split()) in cards["FAIR_CONTROL"]
    assert "warning" not in cards["PLAIN"].lower()
    assert "WARNINGS: 1" in _header(page)

    # It belongs in the right-hand panel, under the ruling it qualifies.
    card = page[page.index("id='claim-FAIR_CONTROL'") : page.index("id='claim-PLAIN'")]
    assert (
        card.index("class='ci-panel'")
        < card.index("class='ci-ruling")
        < card.index("ci-warn")
        < card.index("class='ci-metrics'")
    )
    # A warning does not change the verdict or its colour.
    assert "badge v-ctl'>CONTROL" in card


def _page_with(tmp_path: Path, name: str, **over) -> str:
    return D.render(project(tmp_path / name, claims=claims_doc(**over)))


def test_the_warning_count_is_zero_absent_or_complete(tmp_path):
    assert "WARNINGS: 0" in _header(_page_with(tmp_path, "none", warnings=[]))
    # A results file without that field says nothing about warnings, so neither does the page.
    assert "WARNINGS" not in _header(_page_with(tmp_path, "old"))

    # A warning about a claim that has no card is still counted and still readable, and the
    # text is escaped, since it quotes prose files.
    page = _page_with(
        tmp_path,
        "stray",
        warnings=[
            {"claim": "GONE", "code": "prose_conflict", "why": "report.md:3 quotes <b>1.2</b>"},
            {"claim": "D1", "code": "cannot_fail", "why": "every resample gives 1"},
        ],
    )
    assert "WARNINGS: 2" in _header(page)
    assert "&lt;b&gt;1.2&lt;/b&gt;" in page and "<b>1.2</b>" not in page
    assert "every resample gives 1" in _cards(page)["D1"]
    assert "quotes" not in _cards(page)["D1"]


def test_warnings_about_claims_without_an_id_are_listed_once_and_on_no_card(tmp_path):
    """Without an id a claim is named by its two columns, and two questions about the same
    columns have the same name. The page cannot tell which one is meant, so it does not guess."""

    def unnamed(method: str, target: str, source: str) -> str:
        return (
            _claim("", target).replace('id = ""\n', "").replace('"mean"', f'"{method}"')
            + f'evidence = {{ source = "{source}" }}\n'
        )

    root = tmp_path / "p"
    doc = _adjudicated(
        root,
        unnamed("mean", "claimed = 3.5", "CONTROL: a fair die")
        + unnamed("median", "claimed = 1.0", "CONTROL: the lowest face")
        + unnamed("mean", "claimed_range = [5.0, 6.0]", "the loaded die"),
    )
    assert [w["claim"] for w in doc["warnings"]] == ["rolls.face ~ rolls.face"] * 2

    page = D.render(root)
    assert "WARNINGS: 2" in _header(page) and len(_cards(page)) == 3
    assert "WARNING" not in "".join(_cards(page).values())
    section = page[page.index("id='sec-warnings'") :]
    section = html.unescape(section[: section.index("</section>")])
    assert [section.count(w["why"]) for w in doc["warnings"]] == [1, 1]


# ── a [belief] table that does not load ──────────────────────────────────────

BELIEF = (
    '\n[belief.rests_on]\nfinal_ranking = "score"\n\n'
    '[[belief.nodes]]\nid = "pose"\nkind = "representation"\nlabel = "The docked pose"\n\n'
    '[[belief.nodes]]\nid = "score"\nkind = "method"\nlabel = "The score"\n\n'
    '[[belief.claims]]\nsubject = "score"\npredicate = "depends_on"\nobject = "pose"\n'
    'status = "measured"\nevidence = "rolls.csv"\n'
)


def test_a_belief_table_that_does_not_load_shows_its_error_and_no_older_graph(tmp_path, monkeypatch):
    """With the graph of the last run in its place, an edit that broke the table would look like
    an edit that had no effect."""
    from claimcheck.belief import BeliefGraph

    no_llm_env(monkeypatch)
    root = tmp_path / "p"
    _adjudicated(root, _claim("D1", "claimed = 3.5"), BELIEF)
    (root / "results" / "belief.json").write_text(json.dumps(BeliefGraph.from_project(root).report()))
    ctx = root / "context.toml"
    good = ctx.read_text()

    with serving(root) as c:

        def error(text: str) -> str:
            ctx.write_text(text)
            reply = c.get("/")
            assert reply.status == 200 and "id='claim-D1'" in reply.text
            assert "id='sec-belief'" not in reply.text and "BELIEF GRAPH" not in _header(reply.text)
            (banner,) = re.findall(r" id='sec-belief-error'>(.*?)</div>", reply.text, re.S)
            return banner

        # A node that is not there, then no TOML at all, then a table of the wrong shape.
        assert "no_such_node" in error(good.replace('object = "pose"', 'object = "no_such_node"'))
        assert "TOMLDecodeError" in error(good + "\n[belief\n")
        assert error(good.split("\n[belief.rests_on]")[0].replace("[project]", 'belief = "pose"\n[project]'))
        # The error quotes the table, and the table may hold anything.
        banner = error(good.replace('object = "pose"', "object = \"<img src=x onerror='alert(1)'>\""))
        assert "&lt;img src=x" in banner and "<img" not in banner

        ctx.write_text(good)
        page = c.get("/").text
        assert "sec-belief-error" not in page and "id='sec-belief'" in page
