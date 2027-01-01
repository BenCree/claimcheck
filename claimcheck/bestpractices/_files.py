"""Readers for the files that the checks look at.

A file that is broken or holds something else gives an empty answer, never an error. A check then says that it
could not tell, and the other checks still run.
"""

from __future__ import annotations

import csv
import json
import math
import re
import textwrap
from pathlib import Path
from typing import Any

#: A position, or one edge of a box, as x, y and z in Å.
Vector = tuple[float, float, float]


def text_of(path: Path) -> str:
    """The text of a file, or nothing if it cannot be read."""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def number(text: Any) -> float | None:
    """The number in a cell of a table, or None if there is none.

    Examples
    --------
    >>> number(" 0.25 "), number("n/a"), number(None)
    (0.25, None, None)
    """
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def table(path: Path) -> list[dict[str, str]]:
    """The rows of a CSV or TSV file, each as {column: cell}.

    OpenMM starts the header of its log with a `#`, and that is dropped. If two columns have the same name, nobody can
    tell which cell is which, and there are no rows.
    """
    lines = text_of(path).lstrip("\ufeff#").splitlines()
    if not lines:
        return []
    tabs = "\t" in lines[0]
    try:
        reader = csv.DictReader(lines, delimiter="\t" if tabs else ",", skipinitialspace=True)
        # A spreadsheet can save empty lines below a table, with nothing but commas.
        rows = [row for row in reader if any(row.values())]
    except csv.Error:
        return []
    names = [name for name in reader.fieldnames or () if name]
    return rows if len(set(names)) == len(names) else []


def column(rows: list[dict[str, str]], *patterns: str) -> str | None:
    """The first column of a table whose name fits a pattern, trying the patterns in order.

    Examples
    --------
    >>> column([{"edge": "a~b", "DDG(i->j) (kcal/mol)": "1.2"}], "^ddg")
    'DDG(i->j) (kcal/mol)'
    """
    names = [name for name in (rows[0] if rows else {}) if name]
    for pattern in patterns:
        for name in names:
            if re.search(pattern, name.strip(), re.IGNORECASE):
                return name
    return None


def matrix(path: Path) -> list[list[float]]:
    """A square table of numbers, or an empty list if the file is not one.

    The cells may be separated by commas or by spaces. A header line and an index column, as pandas writes
    them, are dropped.
    """
    # What all lines begin with is dropped. If only the first one begins with a tab, that is the empty corner.
    text = textwrap.dedent(text_of(path))
    lines = [line.rstrip().lstrip(" ") for line in text.splitlines() if line.strip()]
    rows = [re.split(r"\s*,\s*|\s+", line) for line in lines]
    if not rows:
        return []
    # The corner above an index is empty, so it is not a number.
    if number(rows[0][0]) is None:
        rows = [row[1:] for row in rows[1:]]
    # Without an index there can still be a header: one line more than there are columns.
    elif len(rows) == len(rows[0]) + 1:
        rows = rows[1:]
    size = len(rows)
    if size < 2 or any(len(row) != size for row in rows):
        return []
    values = [[number(cell) for cell in row] for row in rows]
    if any(value is None for row in values for value in row):
        return []
    return [[value for value in row if value is not None] for row in values]


def json_object(path: Path) -> dict[str, Any]:
    """The content of a JSON file that holds one object, otherwise an empty one."""
    try:
        content = json.loads(text_of(path))
    except ValueError:
        return {}
    return content if isinstance(content, dict) else {}


def mdp(path: Path) -> dict[str, str]:
    """The settings in a GROMACS `.mdp` file.

    GROMACS does not care about upper and lower case, and passes over every `-` and `_` in a name.
    """
    settings = {}
    for line in text_of(path).splitlines():
        # Everything after a semicolon is a comment.
        name, equals, value = line.partition(";")[0].partition("=")
        if equals:
            settings[re.sub("[-_]", "", name).strip().lower()] = value.strip().lower()
    return settings


def xvg(path: Path) -> list[dict[str, str]]:
    """The rows of a GROMACS `.xvg` file, in the same form as `table`.

    The time is the first column. The names of the others stand in lines such as `@ s0 legend "Potential"`.
    """
    names = ["Time (ps)"]
    rows = []
    for line in text_of(path).splitlines():
        legend = re.match(r'@\s*s\d+\s+legend\s+"(.*)"', line)
        if legend:
            names.append(legend[1])
        elif line.strip() and line[0] not in "#@&":
            rows.append(dict(zip(names, line.split(), strict=False)))
    return rows


def numbers(rows: list[dict[str, str]], name: str | None) -> list[float]:
    """The numbers in one column of a table, in order. Empty cells are left out."""
    values = [number(row.get(name)) for row in rows] if name else []
    return [value for value in values if value is not None]


def structure(path: Path) -> tuple[list[Vector], list[tuple[str, Vector]]]:
    """The three edges of the box, and every atom as (residue name, position), from a PDB or a GROMACS `.gro` file.

    A file without a box gives no edges. Of a file with several frames, only the first one counts.
    """
    lines = text_of(path).splitlines()
    return _gro(lines) if path.suffix.lower() == ".gro" else _pdb(lines)


def _pdb(lines: list[str]) -> tuple[list[Vector], list[tuple[str, Vector]]]:
    """The box and the atoms of a PDB file, where every number has its fixed place in the line."""
    box: list[Vector] = []
    atoms = []
    for line in lines:
        # In a crystal the neighbours of a molecule are turned and shifted copies. Only in the space group P 1 is the
        # next box a plain copy, as in a simulation.
        if line.startswith("CRYST1") and line[55:66].strip() in ("", "P 1", "P1"):
            sizes = [
                number(line[start:end]) for start, end in ((6, 15), (15, 24), (24, 33), (33, 40), (40, 47), (47, 54))
            ]
            box = _edges(*(size or 0 for size in sizes))
        elif line.startswith(("ATOM", "HETATM")):
            position = _position(line[30:38], line[38:46], line[46:54])
            if position:
                atoms.append((line[17:20].strip(), position))
        elif line.startswith("ENDMDL"):
            break
    return box, atoms


def _gro(lines: list[str]) -> tuple[list[Vector], list[tuple[str, Vector]]]:
    """The box and the atoms of a GROMACS `.gro` file. Lengths are in nm there, so they are multiplied by 10."""
    count = number(lines[1]) if len(lines) > 1 else None
    if count is None or len(lines) < count + 3:
        return [], []
    last_atom = int(count) + 2
    atoms = []
    for line in lines[2:last_atom]:
        position = _position(line[20:28], line[28:36], line[36:44], scale=10)
        if position:
            atoms.append((line[5:10].strip(), position))
    # A rectangular box has three numbers. A skewed one has six more, in an order of its own.
    sizes = [(number(word) or 0) * 10 for word in lines[last_atom].split()]
    if len(sizes) not in (3, 9) or 0 in sizes[:3]:
        return [], atoms
    xx, yy, zz, xy, xz, yx, yz, zx, zy = sizes + [0] * (9 - len(sizes))
    return [(xx, xy, xz), (yx, yy, yz), (zx, zy, zz)], atoms


def _position(x: str, y: str, z: str, scale: float = 1) -> Vector | None:
    """Three numbers from their places in a line, or None if one of them is missing."""
    a, b, c = number(x), number(y), number(z)
    return None if a is None or b is None or c is None else (a * scale, b * scale, c * scale)


def _edges(a: float, b: float, c: float, alpha: float, beta: float, gamma: float) -> list[Vector]:
    """The edges of a box from their lengths and the angles between them, as crystallographers write them.

    Examples
    --------
    >>> [[round(x, 1) for x in edge] for edge in _edges(10, 20, 30, 90, 90, 90)]
    [[10, 0, 0], [0.0, 20.0, 0], [0.0, 0.0, 30.0]]
    """
    if not (a and b and c and 0 < alpha < 180 and 0 < beta < 180 and 0 < gamma < 180):
        return []
    cos_a, cos_b, cos_c = (math.cos(math.radians(angle)) for angle in (alpha, beta, gamma))
    sin_c = math.sin(math.radians(gamma))
    # The first edge lies along x, the second one in the plane of x and y, and the third one takes what is left.
    x, y = c * cos_b, c * (cos_a - cos_b * cos_c) / sin_c
    height = c * c - x * x - y * y
    return [(a, 0, 0), (b * cos_c, b * sin_c, 0), (x, y, math.sqrt(height))] if height > 0 else []
