"""The best-practice checks: each one passes on a good file, fails on a bad one, and never passes without a file.

A check that passes because it found nothing to read would be worse than no check.
"""

from __future__ import annotations

import doctest
import json
import math
import os
import random
import re
import subprocess
import sys
import threading
import time
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest

from claimcheck import dashboard, mcp_server, relate, scaffold, scrutiny
from claimcheck.bestpractices import (
    FAIL,
    NA,
    PASS,
    UNTESTABLE,
    Check,
    Context,
    Result,
    _files,
    alchemical,
    at_least,
    at_most,
    enhanced_sampling,
    foundations,
    monte_carlo,
    protein_ff_benchmarks,
    sampling_uncertainty,
    try_out,
)
from claimcheck.bestpractices import __main__ as runner
from claimcheck.bestpractices.__main__ import load_modules, main

REPO = Path(__file__).resolve().parents[1]
MODULES = load_modules()
PAPERS = [m for m in MODULES if m.PAPER.slug != "multi_agent_research"]
CHECKS = {check.id: check for module in PAPERS for check in module.CHECKS}


@pytest.mark.parametrize(
    "module", [sys.modules["claimcheck.bestpractices"], _files, *PAPERS], ids=lambda m: m.__name__
)
def test_the_examples_in_the_docstrings_are_true(module):
    result = doctest.testmod(module)
    assert result.attempted > 0 and result.failed == 0


@pytest.mark.parametrize("check", CHECKS.values(), ids=CHECKS)
def test_every_check_shows_a_file_that_passes_and_one_that_fails(check):
    examples = doctest.DocTestFinder(recurse=False).find(check.fn, check.fn.__name__)[0].examples
    assert {"'PASS'\n", "'FAIL'\n"} <= {example.want for example in examples}


@pytest.mark.parametrize("check", CHECKS.values(), ids=CHECKS)
@pytest.mark.parametrize("text", ["", "\n", "a,b\n", "a\tb\n1\t2\n", "{", "[1, 2]", "nan,inf\n", "\x00\x01"], ids=repr)
def test_an_empty_or_broken_file_is_never_a_pass_and_never_a_crash(check, text):
    names = [
        "edges.csv",
        "ddg.tsv",
        "raw_edges.tsv",
        "cycle_closure.csv",
        "overlap.csv",
        "mixing.csv",
        "exchange.csv",
        "state.csv",
        "md_log.txt",
        "energy.xvg",
        "receipt.json",
        "readouts.json",
        "timing.json",
        "fit.py",
        "md.mdp",
        "system.xml",
        "solvated.pdb",
        "solvated.gro",
    ]
    assert try_out(check.fn, dict.fromkeys(names, text)) == UNTESTABLE
    assert try_out(check.fn, {}) == UNTESTABLE


def test_a_value_that_is_not_a_number_does_not_hide_behind_good_ones():
    for compare in (at_least, at_most):
        result = compare(1, [(1, "a"), (float("nan"), "b"), (1, "c")], "size", "nothing")
        assert result.status == FAIL and "nan (b)" in result.detail


# ── free energies ────────────────────────────────────────────────────────────

RAW = "leg\tligand_i\tligand_j\tDG(i->j) (kcal/mol)\tMBAR uncertainty (kcal/mol)\n"
DDG = "ligand_i\tligand_j\tDDG(i->j) (kcal/mol)\tuncertainty (kcal/mol)\n"


def test_the_two_reports_of_openfe_can_be_read_as_they_are():
    """A repeat that failed has a word where the number would be, and it does not count."""
    good = RAW + "".join(f"{leg}\tA\tB\t{-1.0 - i / 10}\t0.1\n" for leg in ("complex", "solvent") for i in range(3))
    assert try_out(alchemical.enough_repeats, {"raw_edges.tsv": good}) == PASS
    assert try_out(alchemical.enough_repeats, {"raw_edges.tsv": good.replace("-1.2\t0.1", "Error\tError", 1)}) == FAIL
    loop = DDG + "A\tB\t1.0\t0.1\nB\tC\t1.0\t0.1\nA\tC\t2.1\t0.1\n"
    for check in (alchemical.network_has_cycles, alchemical.cycles_close, alchemical.results_are_reliable):
        assert try_out(check, {"ddg_edges.tsv": loop}) == PASS
    assert try_out(alchemical.cycles_close, {"ddg_edges.tsv": loop.replace("2.1", "-2.1")}) == FAIL
    # Its replicas are those of an exchange, and say nothing about how often a transformation was run.
    assert try_out(alchemical.enough_repeats, {"edges.csv": "ligand_a,ligand_b,n_replicas\nA,B,11\n"}) == UNTESTABLE


def test_an_estimator_counts_when_it_is_imported_and_not_when_it_is_mentioned():
    notebook = '{"cells": [{"source": [\n  "from alchemlyb.estimators import MBAR\\n"\n]}]}'
    assert try_out(alchemical.samples_are_decorrelated, {"fit.ipynb": notebook}) == FAIL
    assert (
        try_out(alchemical.samples_are_decorrelated, {"notes.py": '"""Values from pymbar and MBAR."""'}) == UNTESTABLE
    )
    # The workflow of alchemlyb thins the samples by itself.
    for line in ("from alchemlyb.workflows import ABFE\n", "from alchemlyb import workflows\n"):
        assert try_out(alchemical.samples_are_decorrelated, {"fit.py": line}) == PASS


def test_a_loop_adds_up_only_the_edges_on_it():
    """A square with a tail and a diagonal. What is left over in a loop, and its error, come only from the edges of
    that loop."""
    values = [("a", "b", 1.0), ("b", "c", 1.0), ("c", "d", 1.0), ("d", "a", -2.0), ("d", "e", 7.0), ("a", "c", 2.5)]
    cycles = list(alchemical._cycles_in([alchemical.Edge("", (i, j), ddg, 0.3) for i, j, ddg in values]))
    assert [(round(c.left_over, 6), round(c.error, 6)) for c in cycles] == [(1.0, 0.6), (0.5, round(0.27**0.5, 6))]


@pytest.mark.parametrize(
    "tables",
    [
        # Nobody knows the unit of the table with the loop: two others have this column in different units.
        {"old_edges.csv": "A,B,1,0.1\nB,C,1,0.1\nA,C,2,0.1\n"},
        # Two methods in one table, so every pair comes twice.
        {"kJ_edges.csv": 2 * "A,B,1,0.1\nB,C,1,0.1\nA,C,2,0.1\n"},
        # Half of the network is in another table.
        {"kJ_edges.csv": "B,C,1,0.1\n", "old_edges.csv": "A,C,2,0.1\n"},
        # One transformation of the loop failed.
        {"kJ_edges.csv": "A,B,1,0.1\nB,C,1,0.1\nA,C,Error,Error\n"},
    ],
)
def test_a_loop_that_cannot_be_added_up_gets_no_answer(tmp_path, tables):
    """No warning, and no `PASS` either, because the pairs can belong to two networks. The other tables are stars."""
    context = ""
    for unit in ("kcal", "kJ"):
        context += f'[[datasets]]\nid = "{unit}"\nfiles = ["{unit}_edges.csv"]\n'
        context += f'[[variables]]\ndataset = "{unit}"\nname = "ddg"\nunit = "{unit}/mol"\n'
    (tmp_path / "context.toml").write_text(context)
    star = "A,B,1,0.1\nA,D,1,0.1\n"
    for name, rows in ({"kcal_edges.csv": star, "kJ_edges.csv": star, "old_edges.csv": star} | tables).items():
        (tmp_path / name).write_text("ligand_a,ligand_b,ddg,sigma\n" + rows)
    assert alchemical.network_has_cycles(Context(tmp_path)).status == UNTESTABLE
    assert alchemical.cycles_close(Context(tmp_path)).status == UNTESTABLE
    for name in tables:
        (tmp_path / name).write_text("ligand_a,ligand_b,ddg,sigma\n" + 2 * star)
    assert alchemical.network_has_cycles(Context(tmp_path)).status == FAIL


@pytest.mark.parametrize("header", ["target", "protein_id"])
def test_each_target_in_a_table_is_a_network_of_its_own(header):
    """Both proteins have a ligand 26 and a ligand 28. A loop through both networks would mean nothing."""
    table = f"{header},ligand_a,ligand_b,ddg,sigma\nCDK2,26,32,1,0.1\nCDK2,28,32,1,0.1\n"
    table += "MCL1,26,27,5,0.1\nMCL1,28,27,1,0.1\n"
    assert try_out(alchemical.cycles_close, {"edges.csv": table}) == UNTESTABLE
    assert try_out(alchemical.cycles_close, {"edges.csv": table + "MCL1,26,28,4,0.1\n"}) == PASS
    assert try_out(alchemical.cycles_close, {"edges.csv": table + "MCL1,26,28,7,0.1\n"}) == FAIL


def test_two_structures_of_one_target_are_one_network():
    table = "pdb_id,target,ligand_a,ligand_b,ddg,sigma\n1H1Q,CDK2,A,B,1,0.1\n1H1Q,CDK2,B,C,1,0.1\n"
    assert try_out(alchemical.cycles_close, {"edges.csv": table + "1OIU,CDK2,A,C,7,0.1\n"}) == FAIL


@pytest.mark.parametrize(
    ("check", "table"),
    [
        # What stands below a merged cell can be another run, another leg, or another ligand.
        (
            alchemical.cycles_close,
            "ligand_a,ligand_b,repeat,ddg,err\nA,B,1,1.5,0.1\n,,2,3.5,0.1\nB,C,1,1.5,0.1\nA,C,1,3.0,0.1\n",
        ),
        (alchemical.enough_repeats, "ligand_a,ligand_b,leg,n_repeats\nA,B,complex,3\n,,solvent,1\n"),
        (alchemical.network_has_cycles, ",ligand_a,ligand_b,ddg,err\n0,A,B,3,0.1\n1,,C,4,0.1\n2,B,C,1,0.1\n"),
        (alchemical.network_has_cycles, "ligand_a,ligand_b,ddg,err\nA,B,3,0.1\nC,,4,0.1\nB,C,1,0.1\n"),
        # A loop through the lines without a target would lead through both of them.
        (
            alchemical.cycles_close,
            "ligand_a,ligand_b,ddg,err,target\n1,2,1,0.1,CDK2\n1,3,1,0.1,\n4,5,1,0.1,MCL1\n3,4,1,0.1,\n1,4,7,0.1,\n",
        ),
        # A line with the units, and lines that sum up the others.
        (alchemical.results_are_reliable, "edge,ddg,err\n,kJ/mol,kJ/mol\nA~B,6.3,2.0\n"),
        (alchemical.cycles_close, ",ligand_a,ligand_b,ddg,err\n0,A,B,1,0.1\n1,B,C,1,0.1\n2,A,C,2,0.1\nmean,,,1,0.1\n"),
        (alchemical.enough_repeats, "edge,ddg,n_repeats\nA~B,1.0,3\nA~C,0.5,3\nMean,0.75,\n"),
        (alchemical.results_are_reliable, ",ddg,sem\ncount,5.0,5.0\nmean,0.3,0.2\nstd,1.5,0.1\n"),
        # Only the last one of two columns with the same name could be read.
        (alchemical.results_are_reliable, "edge,dg_complex,err,ddg,err\nA~B,-10.1,1.4,1.5,1.5\n"),
    ],
)
def test_a_table_is_read_as_a_whole_or_not_at_all(check, table):
    assert try_out(check, {"edges.csv": table}) == UNTESTABLE


def test_the_table_in_the_docs_can_be_read():
    docs = (REPO / "docs" / "bestpractices.md").read_text(encoding="utf-8")
    table = docs.split("## Tables of free energies")[1].split("```")[1].strip()
    for check in (
        alchemical.enough_repeats,
        alchemical.network_has_cycles,
        alchemical.results_are_reliable,
        alchemical.cycles_close,
    ):
        assert try_out(check, {"edges.csv": table}) == PASS


def test_a_transformation_without_its_number_of_repeats_has_none():
    # A spreadsheet can save empty columns beside a table, and empty lines below it.
    table = "ligand_a,ligand_b,ddg,n_repeats,,\nminocycline,B,1.0,3,,\n"
    for line, answer in ((",,,,,\n", PASS), ("minocycline,C,0.5,,,\n", FAIL)):
        assert try_out(alchemical.enough_repeats, {"edges.csv": table + line}) == answer


@pytest.mark.parametrize("mean", ["ddg_mean", "ddg_avg", "mean ddG", "ddg"])
def test_a_single_repeat_is_not_the_result(mean):
    """The mean leaves 1.4 kcal/mol in this loop. That is fine if its error is 0.5 in each edge, but not if it is 0.3.
    The first repeat leaves 5.6, its error is 0.1, and the scatter of the repeats is 0.9."""
    table = f"ligand_a,ligand_b,ddg_1,err_1,ddg_2,err_2,{mean},ddg_std,ddg_mean_err\n"
    for error, answer in ((0.5, PASS), (0.3, FAIL)):
        rows = f"A,B,3.0,0.1,0.0,0.1,1.5,0.9,{error}\nB,C,2.6,0.1,0.0,0.1,1.3,0.9,{error}\n"
        rows += f"A,C,0.0,0.1,2.8,0.1,1.4,0.9,{error}\n"
        assert try_out(alchemical.cycles_close, {"edges.csv": table + rows}) == answer
        # Nobody can tell what the column with the mean is if it has another name.
        other = table.replace(mean + ",", "average,")
        assert try_out(alchemical.cycles_close, {"edges.csv": other + rows}) == UNTESTABLE


def test_a_reference_against_itself_is_no_loop():
    star = "ligand_a,ligand_b,ddg,sigma\nref,A,1.0,0.1\nref,B,1.5,0.1\nref,ref,0.0,0.0\n"
    assert try_out(alchemical.network_has_cycles, {"edges.csv": star}) == FAIL
    assert try_out(alchemical.cycles_close, {"edges.csv": star}) == UNTESTABLE


def test_a_big_star_is_read_quickly():
    """A search through the whole star for every new ligand would take 20 s."""
    start = time.monotonic()
    rows = "".join(f"compound_{i},reference,1,0.1\n" for i in range(6_000))
    table = "ligand_a,ligand_b,ddg,sigma\n" + rows
    assert try_out(alchemical.network_has_cycles, {"edges.csv": table}) == FAIL
    assert time.monotonic() - start < 10


def test_the_limits_are_in_kcal_and_kj_are_converted():
    # The limit is 1 kcal/mol, and that is 4.184 kJ/mol.
    table = "edge,ddg (kJ/mol),sigma (kJ/mol)\nA~B,40,{}\n"
    assert try_out(alchemical.results_are_reliable, {"edges.csv": table.format(4.1)}) == PASS
    assert try_out(alchemical.results_are_reliable, {"edges.csv": table.format(4.3)}) == FAIL
    loop = "cycle,sum_ddg_kj,sigma\nA-B-C,7,{}\n"
    assert try_out(alchemical.cycles_close, {"cycle_closure.csv": loop.format(2)}) == FAIL, "two errors are 4 kJ/mol"
    assert try_out(alchemical.cycles_close, {"cycle_closure.csv": loop.format(4)}) == PASS, "two errors are 8 kJ/mol"


@pytest.mark.parametrize(
    ("columns", "answer"), [("sum_ddg,sem", PASS), ("closure_error,length", FAIL), ("sum_ddg,err_sum", UNTESTABLE)]
)
def test_a_loop_can_leave_two_standard_errors_or_1_kcal(columns, answer):
    """If there is an error, but its name is not understood, nobody knows how much is fine."""
    table = f"cycle,{columns}\nA-B-C,1.5,0.9\n"
    assert try_out(alchemical.cycles_close, {"cycle_closure.csv": table}) == answer


def test_the_unit_can_stand_in_context_toml_and_a_guess_is_named(tmp_path):
    """`claimcheck` asks for the unit of every column that a claim uses, so the checks have to believe it too."""
    (tmp_path / "ddg.csv").write_text("edge,ddg,sigma\nA~B,4,1.4\n")
    (tmp_path / "cycle_closure.csv").write_text("cycle,sum_ddg\nA-B-C,1.4\n")
    for check in (alchemical.results_are_reliable, alchemical.cycles_close):
        said = check(Context(tmp_path))
        assert said.status == FAIL and ".csv, read as kcal/mol" in said.detail
    files = '[[datasets]]\nid = "d"\nfiles = ["ddg.csv", "cycle_closure.csv"]\n'
    unit = '[[variables]]\ndataset = "d"\nname = "{}"\nunit = "{}"\n'

    def answers(ddg: str, sum_ddg: str) -> list[str]:
        (tmp_path / "context.toml").write_text(files + unit.format("ddg", ddg) + unit.format("sum_ddg", sum_ddg))
        return [
            check(Context(tmp_path)).status for check in (alchemical.results_are_reliable, alchemical.cycles_close)
        ]

    assert answers("kJ/mol", "KiloJ-PER-MOL") == [PASS, PASS]
    assert answers("kcal/mol", "kcal/mol") == [FAIL, FAIL]
    assert "(A~B in ddg.csv)" in alchemical.results_are_reliable(Context(tmp_path)).detail
    # A table that somebody typed can have a space after each comma.
    (tmp_path / "ddg.csv").write_text("edge, ddg, sigma\nA~B, 4, 1.4\n")
    assert answers("kJ/mol", "kJ/mol") == [PASS, PASS]
    # A unit that the checks do not know is not a reason to guess, but a block without a unit is.
    assert answers("J/mol", "eV") == [UNTESTABLE, UNTESTABLE]
    assert answers("", "") == [FAIL, FAIL]


def test_the_unit_of_another_table_does_not_count(tmp_path):
    """One table for each engine, with the same columns in different units, as in the case that showed this."""
    context = ""
    for engine, unit in (("gromacs", "kJ/mol"), ("openmm", "kcal/mol")):
        (tmp_path / f"{engine}_edges.csv").write_text("edge,ddg,sigma\nA~B,4,0.9\n")
        context += f'[[datasets]]\nid = "{engine}"\nfiles = ["./{engine}_edges.csv"]\n'
        context += f'[[variables]]\ndataset = "{engine}"\nname = "ddg"\nunit = "{unit}"\n'
    (tmp_path / "context.toml").write_text(context)
    tables = alchemical._edge_tables(Context(tmp_path))
    errors = {name: round(edge.error, 3) for name, (edge,) in tables.items()}
    assert errors == {"gromacs_edges.csv": 0.215, "openmm_edges.csv": 0.9}
    # A table that is in no dataset could be either of them.
    (tmp_path / "old_edges.csv").write_text("edge,ddg,sigma\nA~B,4,0.9\n")
    assert list(alchemical._edge_tables(Context(tmp_path))) == list(tables)


def test_the_original_of_a_copy_has_the_same_unit(tmp_path):
    """`scaffold` copies a table into data/ and lists only the copy."""
    (tmp_path / "ddg.csv").write_text("edge,ddg,sigma\nA~B,4,4.4\n")
    (tmp_path / "context.toml").write_text(
        '[[datasets]]\nid = "d"\nfiles = ["data/ddg.csv"]\n'
        '[[variables]]\ndataset = "d"\nname = "ddg"\nunit = "kJ/mol"\n'
    )
    said = alchemical.results_are_reliable(Context(tmp_path)).detail
    assert "the worst is 1.05 (A~B in ddg.csv, read as kJ/mol)" in said


@pytest.mark.parametrize(
    ("header", "limit"),
    [
        ("ddg_kcal_mol", 1),
        ("ddg_kJ_per_mol", 4.18),
        ("ddg_kT", 1.69),
        ("ddg (k_B T)", 1.69),
        ("ddg", 1),
        ("ddG / kcal mol-1", 1),
        ("ddg [kcal/mole]", 1),
    ],
)
def test_the_unit_in_the_header_counts(header, limit):
    """One kcal/mol is the limit for the error. In another unit that is another number."""
    for error, answer in ((0.95 * limit, PASS), (1.05 * limit, FAIL)):
        table = f"edge,{header},sigma\nA~B,4,{error}\n"
        assert try_out(alchemical.results_are_reliable, {"ddg.csv": table}) == answer


def test_kt_is_not_found_inside_other_words():
    assert alchemical._factor("dg_k_total") is None and alchemical._factor("dg_300K_T4L") is None


def test_a_unit_is_not_guessed_beside_a_different_one():
    """The repeats are in kJ/mol, and nobody said it of their mean."""
    rows = "A~B,16.0,18.0,17.0,0.5\n"
    table = "edge,ddg_1 (kJ/mol),ddg_2 (kJ/mol),ddg_mean,sem\n" + rows
    assert try_out(alchemical.results_are_reliable, {"edges.csv": table}) == UNTESTABLE
    context = '[[datasets]]\nid = "d"\nfiles = ["edges.csv"]\n'
    context += '[[variables]]\ndataset = "d"\nname = "ddg_1"\nunit = "{}/mol"\n'
    table = "edge,ddg_1,ddg_2,ddg_mean,sem\n" + rows
    for unit, answer in (("kJ", UNTESTABLE), ("kcal", FAIL)):
        files = {"edges.csv": table, "context.toml": context.format(unit)}
        assert try_out(alchemical.results_are_reliable, files) == answer
    table = "edge,ddg (kcal/mol),err (kJ/mol)\nA~B,1.5,2.0\n"
    assert try_out(alchemical.results_are_reliable, {"edges.csv": table}) == UNTESTABLE


@pytest.mark.parametrize("word", ["exp", "meas", "obs", "ref", "lit"])
def test_a_measurement_and_the_distance_to_it_are_not_judged(word):
    check = alchemical.results_are_reliable
    for distance in ("abs_err_calc", "err_calc_abs", "error", "ddg_error", f"sigma_{word}"):
        table = f"edge,ddg_{word},ddg_calc,{distance}\nA~B,40.0,1.2,3.0\n"
        assert try_out(check, {"edges.csv": table}) == UNTESTABLE, distance
    assert try_out(check, {"edges.csv": f"edge,ddg_{word},ddg_calc,sigma\nA~B,40.0,1.2,0.3\n"}) == PASS


def test_a_column_counts_only_if_its_whole_name_is_understood():
    check = alchemical.results_are_reliable
    for name in ("error", "unc_kcal", "ddg_uncertainty", "Std. Err.", "standard error", "SE", "sem [kcal mol^-1]"):
        assert try_out(check, {"edges.csv": f"edge,ddg,{name}\nA~B,1.2,3.0\n"}) == FAIL, name
    # The scatter of the repeats is more than the error of their mean, and the mean of their errors is less.
    for name in ("std", "standard deviation", "err_mean", "mean error", "pred_error", "err_1", "err_abs", "err (%)"):
        assert try_out(check, {"edges.csv": f"edge,ddg,{name}\nA~B,1.2,3.0\n"}) == UNTESTABLE, name
    for name in ("ddg_err_complex", "ddg_mbar_err", "ddg_err_実験"):
        assert try_out(check, {"edges.csv": f"edge,ddg,{name}\nA~B,1.2,3.0\n"}) == UNTESTABLE, name
    for name in ("ddg_1", "ddg_exp", "ddg_uncorrected", "ddg_solvent", "abs_ddg", "|ddG|"):
        assert try_out(check, {"edges.csv": f"edge,{name},sigma\nA~B,1.2,3.0\n"}) == UNTESTABLE, name
    # Transformations that change a charge are often given with and without a correction.
    table = "edge,ddg,ddg_uncorrected,ddg_err\nA~B,1.0,3.4,0.2\n"
    assert try_out(check, {"edges.csv": table}) == PASS
    # The error can stand before the difference.
    table = "edge,ddg_err,ddg_kcal\nA~B,0.2,16.0\n"
    assert try_out(check, {"edges.csv": table}) == FAIL


@pytest.mark.parametrize("columns", ["ddG,ddG_pred,ddG_pred_err", "ddg,err,sem", "ddg,err,err.1"])
def test_two_columns_that_could_be_meant_give_no_answer(columns):
    """One of two results can be a label that a model was trained on. pandas writes err.1 for a second err."""
    assert try_out(alchemical.results_are_reliable, {"edges.csv": f"edge,{columns}\nA~B,1.2,3.0,3.0\n"}) == UNTESTABLE


def test_an_overlap_matrix_from_pandas_or_numpy_can_be_read():
    with_index = ",0,1\n0,0.9,0.1\n1,0.1,0.9\n"
    with_tabs = with_index.replace(",", "\t")
    with_header = "0,1\n0.9,0.1\n0.1,0.9\n"
    with_spaces = "9.0e-01 1.0e-01\n1.0e-01 9.0e-01\n"
    from_a_loop = "\t0.9\t0.1\n\t0.1\t0.9\n"
    for text in (with_index, with_tabs, with_header, with_spaces, from_a_loop):
        assert try_out(alchemical.windows_overlap, {"overlap.csv": text}) == PASS
        assert (
            try_out(
                alchemical.windows_overlap, {"overlap.csv": text.replace("0.1", "0.01").replace("1.0e-01", "1.0e-02")}
            )
            == FAIL
        )


def test_an_overlap_of_something_else_is_no_answer():
    """Each row of the matrix of MBAR adds up to 1. The overlaps of a set of orbitals have ones on the diagonal."""
    assert try_out(alchemical.windows_overlap, {"overlap.csv": "1,0.2,0.01\n0.2,1,0.3\n0.01,0.3,1\n"}) == UNTESTABLE


def test_a_script_with_many_empty_lines_is_read_quickly():
    """The pattern once ran over line ends. Then the time grew with the square of the empty lines, to 14 s for these."""
    start = time.monotonic()
    assert try_out(alchemical.samples_are_decorrelated, {"input.py": "\n" * 40_000 + "import numpy\n"}) == UNTESTABLE
    assert time.monotonic() - start < 10


# ── settings and logs ────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", ["coulombtype", "coulomb-type", "Coulomb_Type"])
def test_gromacs_passes_over_hyphens_in_the_names_of_settings(name):
    assert try_out(foundations.charges_are_summed, {"md.mdp": f"nsteps = 5000\n{name} = PME\n"}) == PASS


def test_openmm_numbers_its_methods_for_charges():
    """0 and 1 are for a molecule without a box, 2 is a reaction field, and 3 to 5 are Ewald sums."""
    system = '<System><Forces><Force cutoff=".9" method="{}" type="NonbondedForce"/></Forces></System>'
    answers = [try_out(foundations.charges_are_summed, {"system.xml": system.format(n)}) for n in range(6)]
    assert answers == [UNTESTABLE] * 3 + [PASS] * 3


def test_a_treatment_of_charges_that_the_paper_does_not_mention_gets_no_answer():
    run = "nsteps = 5000\ncoulombtype = {}\n"
    answers = {
        kind: try_out(foundations.charges_are_summed, {"md.mdp": run.format(kind)})
        for kind in ("P3M-AD", "Ewald", "Cut-off", "cutoff", "Reaction-Field")
    }
    assert list(answers.values()) == [PASS, PASS, FAIL, FAIL, UNTESTABLE]


def test_only_the_longest_run_has_to_be_free_of_berendsen():
    settle = "integrator = md\ndt = 0.002\nnsteps = 50000\npcoupl = Berendsen\n"
    runs = {
        "3_npt/npt.mdp": settle,
        "4_md/md.mdp": "integrator=md ; leap-frog\ndt=0.002\nnsteps=-1\nPcoupl=C-rescale\n",
    }
    assert try_out(foundations.production_has_right_ensemble, runs) == PASS
    assert try_out(foundations.production_has_right_ensemble, {"npt.mdp": settle}) == FAIL
    # The stochastic integrator ignores tcoupl.
    stochastic = "integrator = sd\nnsteps = 9\ntcoupl = berendsen\n"
    assert try_out(foundations.production_has_right_ensemble, {"md.mdp": stochastic}) == PASS


def test_minimisation_and_coarse_grained_runs_are_left_out():
    minimise = "integrator = steep\nnsteps = 5000\nemtol = 100\n"
    beads = "integrator = md\ndt = 0.01\nnsteps = NSTEPS\ncoulombtype = reaction-field\n"
    # They are settled in short steps and with Berendsen coupling, and that is not the production run either.
    settle = "integrator = md\ndt = 0.002\nnsteps = 5000\ntcoupl = berendsen\n"
    for check in foundations.CHECKS:
        assert try_out(check.fn, {"em.mdp": minimise}) == UNTESTABLE
        assert try_out(check.fn, {"1/settle.mdp": settle}) == FAIL
        assert try_out(check.fn, {"1/settle.mdp": settle, "2/martini.mdp": beads}) == UNTESTABLE


OPENMM = '#"Step","Time (ps)","Potential Energy (kJ/mole)","Box Volume (nm^3)"\n'
XVG = '# made by gmx energy\n@    title "GROMACS Energies"\n@ s0 legend "Potential"\n@ s1 legend "Volume"\n'


def test_logs_of_openmm_and_gromacs_are_read_and_a_fixed_box_does_not_count():
    """The volume of a run in a fixed box never changes. That is no drift, and no sign of a steady run either."""
    steady = [-1000.0, -995.0, -1005.0, -998.0, -1002.0, -996.0, -1004.0, -999.0] * 25
    rising = [-1000.0 + 20 * i for i in range(200)]
    for energies, answer in ((steady, PASS), (rising, FAIL), ([-5.0] * 200, UNTESTABLE)):
        openmm = OPENMM + "".join(f"{i},{i},{e},300.0\n" for i, e in enumerate(energies))
        gromacs = XVG + "".join(f"  {i}.000  {e}  300.0\n" for i, e in enumerate(energies))
        assert try_out(sampling_uncertainty.nothing_drifts, {"md_log.txt": openmm}) == answer
        assert try_out(sampling_uncertainty.nothing_drifts, {"energy.xvg": gromacs}) == answer


def test_only_the_log_of_a_run_that_should_be_steady_is_judged():
    """A warning about a run that is meant to change, or about a table that is no log, would be wrong every time."""
    rows = "".join(f"{i},{i},{-1000 + 20 * i},300.0\n" for i in range(200))
    names = {
        FAIL: ["prod/state.csv", "gem/state.csv", "nonequilibrium/state.csv"],
        UNTESTABLE: ["em/state.csv", "1_minimisation/state.csv", "heating_state.csv", "equil/npt/state.csv"],
    }
    for answer, files in names.items():
        for name in files:
            assert try_out(sampling_uncertainty.nothing_drifts, {name: OPENMM + rows}) == answer, name
    # A shorter log can look like this by chance, and an experiment has no time in ps.
    short = OPENMM + "".join(rows.splitlines(keepends=True)[:199])
    assert try_out(sampling_uncertainty.nothing_drifts, {"state.csv": short}) == UNTESTABLE
    measured = "Time (s),Potential (V)\n" + "".join(f"{i},{i}\n" for i in range(200))
    assert try_out(sampling_uncertainty.nothing_drifts, {"steady_state.csv": measured}) == UNTESTABLE


@pytest.mark.parametrize(
    ("times", "equil_ps", "answer"),
    [
        ("Time (ps) 1100 1200", 1000, PASS),
        ("Time (ps) 900 1000", 1000, FAIL),
        ("Time (ps) 100 200", 1000, UNTESTABLE),
        ("Time (ps) 0 100", 1000, UNTESTABLE),
        ("Time (ps) 0 0", 1000, UNTESTABLE),
        ("Time (ns) 1.1 1.2", 1000, UNTESTABLE),
        ("Time (ps) 1100 1200", 0, UNTESTABLE),
        ("Time (ps) 1100 1200", -5, UNTESTABLE),
    ],
)
def test_a_log_with_a_clock_of_its_own_says_nothing_about_the_equilibration(times, equil_ps, answer):
    """A log that starts at zero, or one interval after it, can be right: the production run has set the clock back, or
    a script cuts the first part later. An equilibration of no length can have been a simulation of its own."""
    name, first, second = times.rsplit(maxsplit=2)
    log = f"Step,{name},Density (g/mL)\n1,{first},1.01\n2,{second},1.02\n"
    files = {"run/state.csv": log, "run/receipt.json": json.dumps({"equil_ps": equil_ps})}
    assert try_out(sampling_uncertainty.equilibration_is_cut, files) == answer


def test_the_number_of_samples_can_stand_beside_each_average():
    check = sampling_uncertainty.independent_samples_recorded
    each = '{"rmsd": {"mean": 1.2, "n_eff": 45}, "rg": {"mean": 15.1, "n_eff": 60}}'
    assert try_out(check, {"run_1/readouts.json": each}) == PASS
    assert try_out(check, {"run_1/readouts.json": each.replace("n_eff", "sem")}) == FAIL
    assert try_out(check, {"assay_readouts.json": '{"well_A1": 0.7}'}) == UNTESTABLE


@pytest.mark.parametrize(
    ("names", "answer"),
    [
        (["n_eff", "neff", "rmsd_n_eff", "n_independent", "tau_ps", "tauint", "autocorrelation_time_ps"], PASS),
        (["run_index", "mutation_effect", "protein_efficiency", "tautomer"], FAIL),
    ],
)
def test_the_number_of_samples_is_not_found_inside_another_word(names, answer):
    for name in names:
        files = {"readouts.json": json.dumps({"rmsd": 1.2, name: 3})}
        assert try_out(sampling_uncertainty.independent_samples_recorded, files) == answer, name


def test_the_transitions_of_a_markov_model_are_not_those_of_replicas():
    files = {"msm_transition_matrix.csv": "0.9,0.1\n0.1,0.9\n"}
    assert try_out(enhanced_sampling.replicas_move, files) == UNTESTABLE


# ── the box around a protein ─────────────────────────────────────────────────


def _pdb(cell: str, atoms: list[tuple[str, float, float, float]]) -> str:
    lines = [
        f"ATOM  {i:5d}  CA  {name:<3} A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}"
        for i, (name, x, y, z) in enumerate(atoms, 1)
    ]
    return "\n".join(["CRYST1" + cell, *lines, ""])


def _gro(cell: str, atoms: list[tuple[str, float, float, float]]) -> str:
    lines = [
        f"{i:5d}{name:<5}{'CA':>5}{i:5d}{x / 10:8.3f}{y / 10:8.3f}{z / 10:8.3f}"
        for i, (name, x, y, z) in enumerate(atoms, 1)
    ]
    return "\n".join(["a protein", str(len(atoms)), *lines, cell, ""])


CUBE = "{0:9.3f}{0:9.3f}{0:9.3f}  90.00  90.00  90.00 P 1"
DODECAHEDRON = "{0:9.3f}{0:9.3f}{0:9.3f}  60.00  60.00  90.00 P 1"


@pytest.mark.parametrize(("size", "answer"), [(50, PASS), (49, FAIL)])
def test_the_water_around_a_protein_is_measured_in_boxes_of_any_shape(size, answer):
    """The protein is 30 Å long, so 20 Å are left between two copies in a box of 50 Å."""
    protein = [("ALA", 10, 10, 10), ("GLY", 25, 12, 10), ("LYS", 40, 10, 10)]
    nm = size / 10
    files = {
        "solvated.pdb": [_pdb(CUBE.format(size), protein), _pdb(DODECAHEDRON.format(size), protein)],
        "solv_ions.gro": [
            _gro(f"{nm} {nm} {nm}", protein),
            _gro(f"{nm} {nm} {nm * math.sqrt(0.5):.5f} 0 0 0 0 {nm / 2} {nm / 2}", protein),
        ],
    }
    for name, texts in files.items():
        for text in texts:
            assert try_out(protein_ff_benchmarks.box_is_wide_enough, {name: text}) == answer


def test_only_a_whole_protein_in_its_box_is_measured():
    check = protein_ff_benchmarks.box_is_wide_enough
    protein, water = [("ALA", 10, 10, 10), ("GLY", 30, 10, 10)], [("HOH", float(x), 0, 0) for x in range(40)]
    good = _pdb(CUBE.format(40), protein + water)
    assert try_out(check, {"solvated.pdb": good}) == PASS
    # Later frames of the same file can have a molecule that is cut, and they are not read.
    assert try_out(check, {"solvated.pdb": good + "ENDMDL\n" + _pdb(CUBE.format(25), protein)}) == PASS
    cut_in_two = [("ALA", 0.5, 10, 10), ("GLY", 39.5, 10, 10)]
    # A molecule that is cut at the edge of its box, a box of 1 Å, water alone, and a file without a box.
    for nothing_to_measure in (
        _pdb(CUBE.format(40), cut_in_two),
        _pdb(CUBE.format(1), protein),
        _pdb(CUBE.format(40), water),
        good.split("\n", 1)[1],
    ):
        assert try_out(check, {"solvated.pdb": nothing_to_measure}) == UNTESTABLE


def test_a_crystal_is_not_taken_for_a_box_of_water():
    """1KE6 has a small cell, but its neighbours are turned copies. Only P 1 has plain ones, as a simulation has."""
    protein = [("ALA", 10, 10, 10), ("GLY", 25, 12, 10), ("LYS", 40, 10, 10)]
    for group, answer in (("P 1", FAIL), ("P 1           1", FAIL), ("P 21 21 21    4", UNTESTABLE)):
        text = _pdb(CUBE.format(45).replace("P 1", group), protein)
        assert try_out(protein_ff_benchmarks.box_is_wide_enough, {"waters_and_ions.pdb": text}) == answer


def test_the_distance_to_the_copy_is_never_overestimated():
    """Against the real distance, atom by atom, for random molecules in random boxes. An estimate that is too large
    would let a box pass that is too small."""
    rng = random.Random(1)
    for _ in range(40):
        box = _files._edges(*(rng.uniform(40, 60) for _ in range(3)), *(rng.uniform(60, 110) for _ in range(3)))
        atoms = [tuple(rng.gauss(0, 5) for _ in range(3)) for _ in range(12)]
        copies = [
            tuple(sum(n * edge[axis] for n, edge in zip(steps, box, strict=True)) for axis in range(3))
            for steps in product((-1, 0, 1), repeat=3)
            if any(steps)
        ]
        real = min(
            math.dist(a, [x + s for x, s in zip(b, copy, strict=True)])
            for a in atoms
            for b in atoms
            for copy in copies
        )
        assert real - 15 < protein_ff_benchmarks._distance_to_copy(box, atoms) <= real + 1e-9


def test_the_accepted_moves_of_one_poor_run_are_not_hidden_by_the_others():
    runs = {f"run_{i}/timing.json": f'{{"gcmc_moves_accepted": {n}}}' for i, n in enumerate((900, 800, 40))}
    assert try_out(monte_carlo.enough_accepted_moves, runs) == FAIL


# ── the runner ───────────────────────────────────────────────────────────────

#: Other people's scripts read the output with these two patterns, so the format is part of the interface.
HEADER = re.compile(r"^([a-z0-9_]+)\s+[—-]\s+(.+)$")
ANSWER = re.compile(r"^\s*\[\s*(ok|FAIL|untst|n/a)\s*\]\s+(must|should|consider)\s+(\S+)\s+(.*)$")


def _project(folder: Path, sigma: float) -> Path:
    (folder / "edges.csv").write_text(f"edge,ddg,sigma\nA~B,-1.2,{sigma}\n")
    return folder


def test_the_printed_answers_can_be_read_by_a_script(tmp_path, capsys):
    assert main(["--root", str(_project(tmp_path, 0.2))]) == 0
    out = capsys.readouterr().out.splitlines()
    assert [m[1] for m in map(HEADER.match, out) if m] == [m.PAPER.slug for m in PAPERS]
    answers = {m[3]: m[1] for m in map(ANSWER.match, out) if m}
    assert set(answers) == set(CHECKS)
    assert answers["alch-16"] == "ok" and answers["alch-15"] == "untst"


def test_the_checks_on_ai_agents_are_only_for_projects_that_declare_them(tmp_path, capsys):
    assert main(["--root", str(_project(tmp_path, 0.2))]) == 0
    assert "mar-01" not in capsys.readouterr().out
    main(["--root", str(tmp_path), "--paper", "multi_agent_research"])
    assert "mar-01" in capsys.readouterr().out
    (tmp_path / "context.toml").write_text('[research]\npattern = "orchestrator-worker"\n')
    main(["--root", str(tmp_path)])
    assert "mar-01" in capsys.readouterr().out


def test_only_a_failed_must_changes_the_exit_status(tmp_path, capsys):
    assert main(["--root", str(_project(tmp_path, 5)), "--paper", "alchemical"]) == 1
    assert "alchemical/alch-16" in capsys.readouterr().out
    assert main(["--root", str(tmp_path), "--paper", "alchemical", "--severity", "consider"]) == 0


def test_a_wrong_name_is_an_error_and_not_an_empty_pass(tmp_path, capsys):
    assert main(["--paper", "alchemy"]) == 2
    assert "alchemical" in capsys.readouterr().err
    assert main(["--root", str(tmp_path / "nowhere")]) == 2


def test_a_check_that_breaks_gives_no_answer_and_does_not_stop_the_others(tmp_path):
    from claimcheck.bestpractices.__main__ import ask

    result = ask(Check("x-01", "q", "must", "§1", lambda project: 1 / 0), Context(root=tmp_path))
    assert result.status == UNTESTABLE and "ZeroDivisionError" in result.detail


def test_not_applicable_needs_a_reason():
    with pytest.raises(ValueError, match="reason"):
        Result(NA, "")


def test_only_files_are_read(tmp_path):
    """Opening a pipe would wait for ever. In a folder without the right to enter, asking about a file is an error."""
    _project(tmp_path, 5)
    os.mkfifo(tmp_path / "old_edges.csv")
    # This one lies beside a log, and the check of the equilibration reads every JSON file there.
    (tmp_path / "state.csv").write_text("Time (ps),Density (g/mL)\n1100,1.01\n1200,1.02\n")
    os.mkfifo(tmp_path / "receipt.json")
    (tmp_path / "new_edges.csv").symlink_to(tmp_path / "nowhere")
    closed = tmp_path / "closed"
    closed.mkdir()
    (closed / "edges.csv").touch()
    closed.chmod(0o400)
    try:
        found = {path.name for path in Context(tmp_path).find("*edges.csv")}
        assert found == {"edges.csv"}
        assert main(["--root", str(tmp_path)]) == 1
    finally:
        closed.chmod(0o700)


def test_hidden_folders_are_not_searched(tmp_path):
    for folder in (".snakemake", "runs"):
        (tmp_path / folder).mkdir()
        _project(tmp_path / folder, 0.1)
    assert [p.parent.name for p in Context(root=tmp_path).find("*edges*.csv")] == ["runs"]


def test_the_old_script_gives_the_same_answers(tmp_path):
    _project(tmp_path, 0.2)
    commands = [[str(REPO / "check_bestpractices.py")], ["-m", "claimcheck.bestpractices"]]
    old, new = (
        subprocess.run([sys.executable, *c, "--root", str(tmp_path)], capture_output=True, text=True, cwd=REPO)
        for c in commands
    )
    assert old.returncode == new.returncode == 0 and old.stdout == new.stdout


# ---------------------------------------------------------------------------
# `relate` asks them in every run
# ---------------------------------------------------------------------------

CLAIM = """[project]
name = "p"

[[datasets]]
id = "d"
origin = "computed"
files = ["d.csv"]

[[variables]]
dataset = "d"
name = "x"
unit = "1"

[[relationships]]
id = "MEAN"
x = "d.x"
y = "d.x"
kind = "value"
method = "mean"
resampling_unit = "g"
claimed_range = [2.0, 5.0]
"""


@pytest.fixture
def project(tmp_path) -> Path:
    """A project with a claim that holds, and one calculated free energy with a standard error of 5 kcal/mol."""
    (tmp_path / "context.toml").write_text(CLAIM)
    (tmp_path / "d.csv").write_text("g,x\n" + "".join(f"{g},{x}\n" for g, x in enumerate((3.1, 3.4, 3.5, 3.6, 3.9))))
    return _project(tmp_path, 5)


def _run(root: Path) -> dict:
    assert relate.main([str(root)]) == 0
    return json.loads((root / "results" / "claims.json").read_text())


def test_a_failed_check_is_a_warning_everywhere_and_changes_no_verdict(project, capsys):
    doc = _run(project)
    out = capsys.readouterr().out
    (warning,) = doc["warnings"]
    assert (warning["code"], warning["claim"]) == ("best_practice", "alch-16")
    assert "at most 1 kcal/mol" in warning["why"] and "the worst is 5 (A~B in edges.csv" in warning["why"]
    assert alchemical.PAPER.title in warning["why"]
    assert out.count("WARNING") == 1 and "WARNING best_practice: alch-16" in out and warning["why"] in out
    assert "on the shape of these claims" not in out, "it is not about a claim"

    page = dashboard.render(project)
    assert "WARNING: best practice" in page[page.index("id='sec-warnings'") :] and "WARNINGS: 1" in page
    (said,) = mcp_server._verdicts_and_warnings(project)[2]
    assert said.startswith("BEST_PRACTICE alch-16 ")

    # Neither the verdict nor the two functions that scripts use know about it.
    assert doc["verdicts"] == {"agrees": 1}
    assert relate.check(project)["warnings"] == [] and scrutiny.main([str(project), "--check"]) == 0

    # With a better result the warning is gone.
    _project(project, 0.2)
    capsys.readouterr()
    assert _run(project)["warnings"] == [] and "best-practice" not in capsys.readouterr().out


def test_the_two_kinds_of_warnings_are_counted_apart(project, capsys):
    (project / "context.toml").write_text(CLAIM.replace("claimed_range = [2.0, 5.0]", "claimed = 3.5"))
    _run(project)
    out = capsys.readouterr().out
    assert "  1 warning(s) on the shape" in out and "  1 best-practice check(s) failed" in out


def test_a_file_name_that_is_no_text_does_not_stop_a_run(project):
    """An old ZIP file from Windows can leave such names behind, and they cannot be printed or saved."""
    name = os.fsdecode(b"edges_\xb5M.csv")
    said = Context(project).name(project / name)
    assert said.isprintable() and said != Context(project).name(project / os.fsdecode(b"edges_\xb6M.csv"))
    # A Mac accepts no such name.
    if sys.platform == "linux":
        (project / "edges.csv").rename(project / name)
        (warning,) = _run(project)["warnings"]
        assert f"A~B in {said}" in warning["why"]
        assert said in dashboard.render(project)


def test_a_project_that_is_not_finished_is_not_asked_about_its_ai_agents(tmp_path, capsys):
    """Those checks look at the records of Snakemake, and `relate` can run before there are any."""
    (tmp_path / "m.csv").write_text("a,b\n1,2\n2,3\n3,5\n")
    new = scaffold.scaffold(tmp_path / "new", tmp_path / "m.csv")["directory"]
    assert _run(Path(new))["warnings"] == _run(Path(new))["warnings"] == []
    capsys.readouterr()
    main(["--root", new])
    assert "[ FAIL ] should   mar-11" in capsys.readouterr().out


def test_advice_is_marked_as_advice(tmp_path):
    (tmp_path / "edges.csv").write_text("ligand_a,ligand_b,ddg,sigma\nA,B,1,2\n")
    why = {w["claim"]: w["why"] for w in runner.failed_checks(tmp_path)[0]}
    assert list(why) == ["alch-13", "alch-16"]
    assert why["alch-13"].endswith("§12. This one is only advice") and why["alch-16"].endswith("§12")


def test_a_script_of_the_project_is_not_taken_for_a_module(project):
    """`python -m` looks for modules in the project first, and `statistics.py` is a likely name for a script there."""
    for name in ("statistics", "fractions", "numbers", "decimal"):
        (project / f"{name}.py").write_text("raise SystemExit('a script of the project was run')\n")
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    r = subprocess.run([sys.executable, "-m", "claimcheck.relate", "."], cwd=project, env=env, capture_output=True)
    assert r.returncode == 0 and b"WARNING best_practice: alch-16" in r.stdout, r.stdout + r.stderr


@pytest.mark.parametrize("trouble", ["an error", "a program that ends", "no time"])
def test_no_trouble_with_the_checks_costs_the_verdicts(project, trouble, monkeypatch, capsys):
    def failed_checks(root):
        # A lack of memory can end the program right here, so the verdicts have to be saved by now.
        assert json.loads((root / "results" / "claims.json").read_text())["verdicts"] == {"agrees": 1}
        if trouble == "an error":
            raise OSError("the drive is gone")
        if trouble == "a program that ends":
            raise SystemExit("bye")
        return [], False

    monkeypatch.setattr(runner, "failed_checks", failed_checks)
    doc = _run(project)
    assert doc["verdicts"] == {"agrees": 1} and doc["warnings"] == []
    said = {
        "an error": "the best-practice checks gave no answer (OSError: the drive is gone)",
        "a program that ends": "the best-practice checks gave no answer (SystemExit: bye)",
        "no time": "there was no time for every best-practice check",
    }
    assert f"  WARNING: {said[trouble]}" in capsys.readouterr().out


def test_a_run_does_not_wait_for_a_check_that_takes_too_long(tmp_path, monkeypatch):
    done, daemon = threading.Event(), []

    def fails(project):
        return Result(FAIL, "no")

    def waits(project):
        daemon.append(threading.current_thread().daemon)
        done.wait(60)
        return Result(FAIL, "too late")

    checks = [Check(name, "Is it good?", "must", "§1", fn) for name, fn in (("quick", fails), ("slow", waits))]
    monkeypatch.setattr(runner, "load_modules", lambda: [SimpleNamespace(PAPER=alchemical.PAPER, CHECKS=checks)])
    found, all_asked = runner.failed_checks(tmp_path, seconds=1)
    done.set()
    assert [w["claim"] for w in found] == ["quick"] and not all_asked
    assert daemon == [True], "or the program could not end before this check does"


def test_a_run_leaves_a_big_file_to_the_command(project, monkeypatch):
    """Without its big file a check could give a wrong answer, so it gives none."""
    (project / "state.csv").write_text("Time (ps),Density (g/mL)\n7,1.01\n8,1.02\n")
    (project / "receipt.json").write_text(json.dumps({"equil_ps": 9, "more": "x" * 100}))
    failed = {}
    for limit in (200, 100, 20):
        monkeypatch.setattr(runner, "MAX_BYTES", limit)
        failed[limit] = [w["claim"] for w in runner.failed_checks(project)[0]]
    assert failed == {200: ["alch-16", "unc-11"], 100: ["alch-16"], 20: []}
    # The small one beside it would be asked about alone, and is not.
    (project / "old_edges.csv").write_text("edge,ddg,sigma\nA,1,5\n")
    monkeypatch.setattr(runner, "MAX_BYTES", (project / "old_edges.csv").stat().st_size)
    assert (project / "edges.csv").stat().st_size > runner.MAX_BYTES and runner.failed_checks(project) == ([], True)
    assert main(["--root", str(project)]) == 1


def test_the_document_lists_every_check():
    """The table in the document is made from the checks. If this fails, copy the table that the error shows into
    it."""
    rows = ["| check | question | from | reads |", "|---|---|---|---|"]
    for module in PAPERS:
        for check in module.CHECKS:
            paper = f"[{module.PAPER.slug}]({module.PAPER.url})"
            # A `*` of a file name needs a backslash. Without it Markdown takes two of them as italics and hides them.
            measures = check.measures.replace("*", r"\*")
            rows.append(f"| `{check.id}` | {check.question} | {paper} {check.section} | {measures} |")
    wanted = "\n".join(rows)
    assert wanted in (REPO / "docs" / "bestpractices.md").read_text(encoding="utf-8"), wanted
