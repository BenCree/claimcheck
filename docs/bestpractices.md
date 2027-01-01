# Basic checks for simulations

These checks catch the mistakes that are easy to make and easy to see: too few repeats, windows that do not
overlap, a run that is still settling. Each one reads files that you already have, compares one kind of number
with one limit, and names the paper that the limit comes from.

```bash
python -m claimcheck.bestpractices --root my_project
```

Your project needs no `context.toml` for this. The files are found by their names, in any folder below the
one that you give.

```
 [ FAIL ] must     alch-15    Do neighbouring lambda windows overlap by at least 0.03?
            -> overlap of neighbouring windows: 1 of 11 below 0.03, the worst is 0.012 (windows 4 and 5 in edge_7/overlap.csv)
            §8.5
```

| answer | what it means |
|---|---|
| `ok` | the numbers were found, and they are fine |
| `FAIL` | the numbers were found, and at least one is not fine |
| `untst` | there is no file that the check can judge, so nothing is known. This is never a pass |
| `n/a` | the question does not apply |

The command ends with exit status 1 if a `must` fails, so it can stop a script or a CI run. `--severity must`
leaves out the advice, `--paper alchemical` asks only the checks of one paper, and `--list` shows them all.

## When your claims are judged

`relate` asks these checks as well when it judges the claims of a project. It warns about each one that fails, on the
screen, in `results/claims.json` and on the dashboard. The verdicts stay as they are.

```
  WARNING best_practice: alch-15
      Do neighbouring lambda windows overlap by at least 0.03? No: overlap of neighbouring windows: 1 of 11 below
      0.03, the worst is 0.012 (windows 4 and 5 in edge_7/overlap.csv). From Best Practices for Alchemical Free
      Energy Calculations, §8.5
```

No warning does not mean that all is well. A check that finds no file says nothing there, and so does one that would
have to read a file of more than 20 MB. After 10 seconds `relate` goes on without the rest, and says so on the screen.
The command above takes its time and shows every answer.

Snakemake judges the claims again when a claim or its data have changed. It does not know the files that the checks
read. After you have repaired one of those, run `snakemake -c1 --forcerun check_claims`. A run through
[MCP](propose_and_mcp.md) does that by itself.

## The checks

| check | question | from | reads |
|---|---|---|---|
| `alch-02` | Was every transformation run at least 3 times? | [alchemical](https://livecomsjournal.org/index.php/livecoms/article/view/v2i1e18378) §8.7, §12 | \*edges\* or \*ddg\*, .csv or .tsv, with n_repeats, or the raw report of OpenFE |
| `alch-05` | Are the equilibration and correlated samples removed before the free energy is estimated? | [alchemical](https://livecomsjournal.org/index.php/livecoms/article/view/v2i1e18378) §8.1, §8.2 | \*.py and \*.ipynb that import pymbar or alchemlyb |
| `alch-13` | Does the network of transformations have closed loops? | [alchemical](https://livecomsjournal.org/index.php/livecoms/article/view/v2i1e18378) §7.1.1, §12 | \*edges\* or \*ddg\*, .csv or .tsv, with both ligands, or \*cycle\*closure\*.csv |
| `alch-15` | Do neighbouring lambda windows overlap by at least 0.03? | [alchemical](https://livecomsjournal.org/index.php/livecoms/article/view/v2i1e18378) §8.5 | \*overlap\*.csv, one overlap matrix per leg |
| `alch-16` | Is every standard error at most 1 kcal/mol, and every difference at most 15 kcal/mol? | [alchemical](https://livecomsjournal.org/index.php/livecoms/article/view/v2i1e18378) §12 | \*edges\* or \*ddg\*, .csv or .tsv, with a ddg and its standard error |
| `alch-17` | Does every closed loop add up to zero, within the larger of 1 kcal/mol and 2 standard errors? | [alchemical](https://livecomsjournal.org/index.php/livecoms/article/view/v2i1e18378) §8.5. The limit is our own rule of thumb | \*cycle\*closure\*.csv, or \*edges\* or \*ddg\*, .csv or .tsv, with both ligands |
| `es-07` | Do the replicas move to another state in at least 30 % of the attempts? | [enhanced_sampling](https://livecomsjournal.org/index.php/livecoms/article/view/v4i1e1583) §8.1.1 | \*mixing\*.csv or \*exchange\*.csv, one transition matrix per run |
| `found-01` | Are charges in a periodic box treated with an Ewald sum (PME), not with a plain cutoff? | [foundations](https://livecomsjournal.org/index.php/livecoms/article/view/v1i1e5957) §3.4.1, §4.7 | \*.mdp (GROMACS), \*system\*.xml (OpenMM) |
| `found-08` | Is the production run free of Berendsen temperature and pressure coupling? | [foundations](https://livecomsjournal.org/index.php/livecoms/article/view/v1i1e5957) §4.4.3, §4.5.3 | \*.mdp (GROMACS) |
| `found-19` | Is the time step at most 1 fs with free bonds to hydrogen, and at most 4 fs with fixed ones? | [foundations](https://livecomsjournal.org/index.php/livecoms/article/view/v1i1e5957) §4.6.4 | \*.mdp (GROMACS) |
| `mc-03` | Did every Monte Carlo run accept at least 100 moves? | [monte_carlo](https://livecomsjournal.org/index.php/livecoms/article/view/v6i1e3289) §12.2.1. The limit is our own rule of thumb | \*timing\*.json, \*moves\*.json or \*gcmc\*.json with moves_accepted |
| `ffb-03` | Is there at least 10 Å of water between the protein and the edge of its box? | [protein_ff_benchmarks](https://livecomsjournal.org/index.php/livecoms/article/view/v6i1e3871) §5.1.2 | \*solv\*, \*system\* or \*ions\*, .pdb or .gro, with the box and a whole protein |
| `unc-02` | Is the number of independent samples recorded with every average? | [sampling_uncertainty](https://livecomsjournal.org/index.php/livecoms/article/view/v1i1e5067) §7.3.1 | readouts.json with n_eff |
| `unc-10` | Do energy, temperature, volume and density stay put, with halves at most 1 standard deviation apart? | [sampling_uncertainty](https://livecomsjournal.org/index.php/livecoms/article/view/v1i1e5067) §2, §4.1. The limit is our own rule of thumb | \*state\*.csv or md_log\* (OpenMM), energy\*.xvg (GROMACS), with 200 rows or more |
| `unc-11` | Is the equilibration left out of the averages? | [sampling_uncertainty](https://livecomsjournal.org/index.php/livecoms/article/view/v1i1e5067) §2, §5 | the same logs, and equil_ps, counted from the start of the simulation, in a JSON file beside them |

A log is left out if its name or its folder has a word such as em, minimisation, heating, annealing or equilibration
in it, because such a run is meant to change. The settings for GROMACS are not judged in a project with coarse-grained
beads, which follow other rules. A step of 10 fs or more shows them.

A question is not a law. If a limit does not fit your system, say why in your notes, and leave the check as it is.

## Tables of free energies

Every check of a network can read this table:

```
ligand_a,ligand_b,ddg (kcal/mol),err (kcal/mol),n_repeats
A,B,1.5,0.2,3
B,C,0.7,0.2,3
A,C,2.1,0.3,3
```

A table is read as a whole or not at all, because a wrong answer is worse than none.

- **Every line names its transformation.** The two ligands can also be called `ligand_i` and `ligand_j`, `lig_1` and
  `lig_2`, or `state_a` and `state_b`. Merged cells leave lines without a name, and so do the means below a table. A
  table with such a line gets no answer.
- **The result is called `ddg`.** Its standard error is called `err`, `error`, `standard error`, `stderr`, `se`, `sem`,
  `sigma`, `unc`, `uncert` or `uncertainty`. Next to `ddg` there may also be `calc`, `calculated`, `pred`, `predicted`,
  `fep`, `mean`, `avg` or `average`, as in `ddg_mean` or `ddg_calc_err`. A column with anything else in its name is
  passed over: `ddg_1` is one repeat, `ddg_exp` a measurement, `err_abs` the distance to it, and `ddg_std` the scatter
  of the repeats. So is `error` in a table with a measurement, because there it is mostly the distance as well.
- **There is one result and one error.** In a table with `ddg` and `ddg_calc`, or with `err` and `sem`, nobody can tell
  which one counts.
- **The numbers are plain.** A cell with `1,5`, `2.4*` or a word counts as a run that failed, and is passed over.
- **The unit is kcal/mol, kJ/mol or kT.** It stands in the header of the column or in `context.toml`. Without one, the
  numbers count as kcal/mol. A table with two units gets no answer, and neither does one in no dataset if others have
  its column in different units.

If a table has a column such as `target` or `protein`, each target is a network of its own. Before `alch-13` warns, it
looks for loops in all tables, also in those that get no answer. If it finds one there, it does not warn. `alch-17`
goes round as many loops as the network has independent ones, and not round every possible one. In a table of loops, the
sum stands in a column that begins with `sum` or `closure`, and its standard error has one of the names above.

## Files that are quick to make

| you use | command or function | save it as |
|---|---|---|
| OpenFE | `openfe gather results/ --report ddg -o ddg_edges.tsv` | `ddg_edges.tsv` |
| OpenFE | `openfe gather results/ --report raw -o raw_edges.tsv` | `raw_edges.tsv` |
| pymbar | `mbar.compute_overlap()["matrix"]` | `overlap.csv`, one per leg |
| openmmtools | `analyzer.generate_mixing_statistics().transition_matrix` | `mixing.csv` |
| OpenMM | `StateDataReporter` with `time=True` | `state.csv` or `md_log.txt` |
| OpenMM | `XmlSerializer.serialize(system)` | `system.xml` |
| GROMACS | `gmx energy -f ener.edr` | `energy.xvg` |
| any program | the start structure, protein and water in the box | `solvated.pdb` or `solvated.gro` |

## Add a check

1. Pick the module of the paper in `claimcheck/bestpractices/`, or start one with a `PAPER` and a list of `CHECKS`.
2. Write a function that takes the project and returns a `Result`. `at_least` and `at_most` do the comparing and
   the wording.
3. Show in its docstring a file that passes and one that fails. The tests run both.
4. Copy the new row into the table above. The test that compares it prints the row.

Good checks are small. They read a file that people have anyway, and they can fail.

`multi_agent_research` is the odd one out. It looks at how a project divides work between AI agents, and it only
runs if the `context.toml` has a `[research]` table, or if you ask for it with `--paper`. It judges a finished
project, so `relate` never asks it.
