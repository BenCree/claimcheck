"""The best-practice checks: each one passes on a good file, fails on a bad one, and never passes without a file.

A check that passes because it found nothing to read would be worse than no check.
"""

from __future__ import annotations

import doctest
import math
import random
import re
import subprocess
import sys
from itertools import product
from pathlib import Path

import pytest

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
    foundations,
    monte_carlo,
    protein_ff_benchmarks,
    sampling_uncertainty,
    try_out,
)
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
        "transitions.csv",
        "exchange.csv",
        "state.csv",
        "md_log.txt",
        "energy.xvg",
        "receipt.json",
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


def test_an_estimator_counts_when_it_is_imported_and_not_when_it_is_mentioned():
    notebook = '{"cells": [{"source": [\n  "from alchemlyb.estimators import MBAR\\n"\n]}]}'
    assert try_out(alchemical.samples_are_decorrelated, {"fit.ipynb": notebook}) == FAIL
    assert (
        try_out(alchemical.samples_are_decorrelated, {"notes.py": '"""Values from pymbar and MBAR."""'}) == UNTESTABLE
    )


def test_a_loop_adds_up_only_the_edges_on_it():
    """A square with a tail and a diagonal. What is left over in a loop, and its error, come only from the edges of
    that loop."""
    values = [("a", "b", 1.0), ("b", "c", 1.0), ("c", "d", 1.0), ("d", "a", -2.0), ("d", "e", 7.0), ("a", "c", 2.5)]
    cycles = list(alchemical._cycles_in([alchemical.Edge("", (i, j), ddg, 0.3) for i, j, ddg in values]))
    assert [(round(c.left_over, 6), round(c.error, 6)) for c in cycles] == [(1.0, 0.6), (0.5, round(0.27**0.5, 6))]


def test_a_table_with_the_same_pair_twice_is_not_one_network():
    """Two methods in one table: a loop with edges from both would mean nothing."""
    rows = "ligand_a,ligand_b,ddg,sigma\nA,B,1,0.1\nB,C,1,0.1\nA,C,2,0.1\nA,B,9,0.1\n"
    assert try_out(alchemical.cycles_close, {"edges.csv": rows}) == UNTESTABLE


def test_the_limits_are_in_kcal_and_kj_are_converted():
    # The limit is 1 kcal/mol, and that is 4.184 kJ/mol.
    table = "edge,ddg (kJ/mol),sigma (kJ/mol)\nA~B,40,{}\n"
    assert try_out(alchemical.results_are_reliable, {"edges.csv": table.format(4.1)}) == PASS
    assert try_out(alchemical.results_are_reliable, {"edges.csv": table.format(4.3)}) == FAIL


def test_the_distance_to_the_experiment_is_not_a_standard_error():
    table = "edge,ddg_exp,ddg_calc,abs_err_calc\nA~B,40.0,1.2,3.0\n"
    assert try_out(alchemical.results_are_reliable, {"edges.csv": table}) == UNTESTABLE


def test_an_overlap_matrix_from_pandas_or_numpy_can_be_read():
    with_index = ",0,1\n0,0.9,0.1\n1,0.1,0.9\n"
    with_header = "0,1\n0.9,0.1\n0.1,0.9\n"
    with_spaces = "9.0e-01 1.0e-01\n1.0e-01 9.0e-01\n"
    for text in (with_index, with_header, with_spaces):
        assert try_out(alchemical.windows_overlap, {"overlap.csv": text}) == PASS
        assert (
            try_out(
                alchemical.windows_overlap, {"overlap.csv": text.replace("0.1", "0.01").replace("1.0e-01", "1.0e-02")}
            )
            == FAIL
        )


# ── settings and logs ────────────────────────────────────────────────────────


def test_openmm_numbers_its_methods_for_charges():
    """0 and 1 are for a molecule without a box, 2 is a cutoff in a box, and 3 to 5 are Ewald sums."""
    system = '<System><Forces><Force cutoff=".9" method="{}" type="NonbondedForce"/></Forces></System>'
    answers = [try_out(foundations.charges_are_summed, {"system.xml": system.format(n)}) for n in range(6)]
    assert answers == [UNTESTABLE, UNTESTABLE, FAIL, PASS, PASS, PASS]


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
    beads = "integrator = md\ndt = 0.02\nnsteps = 5000\ncoulombtype = reaction-field\n"
    for check in (foundations.charges_are_summed, foundations.step_is_short_enough):
        assert try_out(check, {"em.mdp": minimise, "martini.mdp": beads}) == UNTESTABLE


XVG = '# made by gmx energy\n@    title "GROMACS Energies"\n@ s0 legend "Potential"\n@ s1 legend "Volume"\n'


def test_logs_of_openmm_and_gromacs_are_read_and_a_fixed_box_does_not_count():
    """The volume of a run in a fixed box never changes. That is no drift, and no sign of a steady run either."""
    noise = [-1000.0, -995.0, -1005.0, -998.0, -1002.0, -996.0, -1004.0, -999.0]
    openmm = '#"Step","Time (ps)","Potential Energy (kJ/mole)","Box Volume (nm^3)"\n'
    steady = {
        "md_log.txt": openmm + "".join(f"{i},{i},{e},300.0\n" for i, e in enumerate(noise)),
        "energy.xvg": XVG + "".join(f"  {i}.000  {e}  300.0\n" for i, e in enumerate(noise)),
    }
    for name, text in steady.items():
        assert try_out(sampling_uncertainty.nothing_drifts, {name: text}) == PASS
        for i, e in enumerate(noise):
            text = text.replace(str(e), str(-1000.0 + 20 * i))
        assert try_out(sampling_uncertainty.nothing_drifts, {name: text}) == FAIL
    assert try_out(sampling_uncertainty.nothing_drifts, {"state.csv": openmm + "1,1,-5.0,300.0\n" * 9}) == UNTESTABLE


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


def test_the_document_lists_every_check():
    """The table in the document is made from the checks. If this fails, copy the table that the error shows into
    it."""
    rows = ["| check | question | from | reads |", "|---|---|---|---|"]
    for module in PAPERS:
        for check in module.CHECKS:
            paper = f"[{module.PAPER.slug}]({module.PAPER.url})"
            rows.append(f"| `{check.id}` | {check.question} | {paper} {check.section} | {check.measures} |")
    wanted = "\n".join(rows)
    assert wanted in (REPO / "docs" / "bestpractices.md").read_text(encoding="utf-8"), wanted
