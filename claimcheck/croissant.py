"""Write a project as Croissant, the format that tells a program how to load a dataset.

    python -m claimcheck.croissant <project> [<out.json>]    # without a file: results/croissant.json

Croissant is a format from MLCommons (https://docs.mlcommons.org/croissant/). Programs that load data read it, and
`mlcroissant` is the official one. The file lists every table with its digest and every column with its type, so such
a program gets the rows without anybody opening the table first. It is written in JSON-LD, which is JSON where every
key stands for a web address.

Croissant 1.1 has no place for two things that we know. One is the unit of a column. The other is what people claim
about the data, with the verdict and the place where the claim was found. Both go in under claimcheck's own terms
(see `namespace`). A reader that does not know those skips them, and the rest is ordinary Croissant.

This module needs only the standard library.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from claimcheck._croissant_context import CONTEXT as _CROISSANT_CONTEXT
from claimcheck._io import atomic_write_text, command, low_and_high, read_context, read_json
from claimcheck.emit import project_name, project_table
from claimcheck.exceptions import ProjectError
from claimcheck.namespace import NS, escaped

__all__ = ["build", "file_id", "render", "sha256", "slug"]


def sha256(p: Path) -> str:
    """The SHA-256 of a file, which is its fingerprint: it changes when any byte of the file does."""
    # In pieces of 1 MiB, so that the file may be larger than the memory.
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def slug(name: str) -> str:
    """The text with a `_` in place of everything that is not a letter or a digit.

    A Croissant `@id` is read like a web address, where a `/`, a `#` or a `..` means something, and `mlcroissant`
    refuses one with a space.

    Examples
    --------
    >>> slug("my data.csv")
    'my_data_csv'
    """
    return "".join(c if c.isalnum() else "_" for c in str(name))


def file_id(rel: str) -> str:
    """The `@id` of a file, made from its whole path in the project.

    The name alone is not enough: two folders can each have an `edges.csv`, and a reader takes everything with one
    `@id` for one thing, without a word. The id also does not depend on the other files, so it stays the same when a
    dataset is added.

    Two paths can still give the same id, such as `arm_a/edges.csv` and `arm/a_edges.csv`. `build` refuses those.

    Examples
    --------
    >>> file_id("arm_a/edges.csv")
    'arm_a_edges_csv'
    """
    return slug(str(rel))


def _content_url(root: Path, rel: str, out_dir: Path | str | None) -> str:
    """The path to a data file from the folder where the Croissant file goes, because a reader starts from there."""
    if out_dir is None:
        return rel
    try:
        return os.path.relpath(root / rel, Path(out_dir))
    except ValueError:
        # On Windows there is no such path from one drive to another. An absolute one still loads.
        return str((root / rel).resolve())


def _name_in_file(path: Path, column: str) -> str:
    """The name of a column as the header of the file has it, which can be ` value` with a space, as in "id, value".

    claimcheck takes the space off. Other programs do not, and would not find the column under the short name.
    """
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return next((name for name in next(csv.reader(fh), []) if name.strip() == column), column)


def _data_type(root: Path, files: list[str], column: str) -> str:
    """The type of a column (`sc:Integer`, `sc:Float` or `sc:Text`), read off its values.

    The type decides whether a reader hands out numbers or pieces of text. Nobody has to declare it, because the table
    already shows it. A column without any value stays text, since nothing is known about it.
    """
    # Every value that is not empty, from all files of the dataset.
    vals = []
    for rel in files:
        p = root / rel
        if not p.is_file():
            continue
        with p.open(newline="", encoding="utf-8-sig") as fh:
            rows = csv.reader(fh)
            header = [name.strip() for name in next(rows, [])]
            if column in header:
                # If two columns have this name, the first one counts, as in `datasets`. A row can end before it.
                at = header.index(column)
                vals += [row[at].strip() for row in rows if at < len(row) and row[at].strip()]
    # The narrowest type that fits all of them.
    if not vals:
        return "sc:Text"
    try:
        for v in vals:
            int(v)
        return "sc:Integer"
    except ValueError:
        pass
    try:
        for v in vals:
            # `nan` and `inf` are numbers to Python, but nobody measured them.
            if not math.isfinite(float(v)):
                return "sc:Text"
        return "sc:Float"
    except ValueError:
        return "sc:Text"


def _json_safe(obj: Any) -> Any:
    """The same document, with None for every number that is not finite, and every date as text.

    An open end of a `claimed_range` is infinite, and JSON has no word for that (RFC 8259, section 6). Python would
    write `Infinity` and also read it back, so nothing would look wrong here, but a stricter reader refuses the whole
    file. As a null the open end keeps its place, and nobody can take it for a limit. JSON has no dates either, and
    TOML does.

    Examples
    --------
    >>> _json_safe({"claimedRange": [1.0, float("inf")]})
    {'claimedRange': [1.0, None]}
    """
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, datetime.date):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def refuse_shared_ids(root: Path, datasets: list[dict[str, Any]], id_of: Callable[[str], str] = file_id) -> None:
    """Stop if two files would get the same id, which `id_of` makes from the path.

    A reader would take them for one file with two digests. Only the author knows which of the two can be renamed.
    """
    seen: dict[str, str] = {}
    for dataset in datasets:
        for rel in dataset["files"]:
            prior = seen.setdefault(id_of(rel), rel)
            if prior != rel:
                raise ProjectError(
                    f"{root / 'context.toml'} declares {prior!r} and {rel!r}, which are different files with one @id "
                    f"({id_of(rel)!r}), so a reader would take them for one file. Rename one of the two"
                )


def _file_object(root: Path, rel: str, dataset: dict[str, Any], out_dir: Path | str | None) -> dict[str, Any]:
    """The entry for one file: where it is, its digest, and where it came from."""
    entry = {
        "@type": "cr:FileObject",
        "@id": file_id(rel),
        "name": file_id(rel),
        "contentUrl": _content_url(root, rel, out_dir),
        "encodingFormat": "text/csv",
        "sha256": sha256(root / rel),
        # Whether the project computed the file or a person put it there. A reader may not trust both the same.
        f"{NS}origin": dataset["origin"],
    }
    if dataset.get("level"):
        entry[f"{NS}level"] = dataset["level"]
    # `sha256` above is the digest that the file has now. `pinnedSha256` is the one that was written down when the
    # person put it there.
    if dataset["origin"] == "manual":
        entry[f"{NS}manualSource"] = dataset.get("source")
        entry[f"{NS}retrieved"] = dataset.get("retrieved")
        entry[f"{NS}pinnedSha256"] = dataset.get("sha256")
    return entry


def _field(root: Path, variable: dict[str, Any], files: list[str], table: str) -> dict[str, Any]:
    """The entry for one column of the record set `table`. Croissant calls it a field, and takes it from one file."""
    entry = {
        "@type": "cr:Field",
        "@id": f"{table}/{escaped(variable['name'])}",
        "name": variable["name"],
        "description": variable.get("description", ""),
        "dataType": _data_type(root, files, variable["name"]),
        "source": {
            "fileObject": {"@id": file_id(files[0])},
            "extract": {"column": _name_in_file(root / files[0], variable["name"])},
        },
    }
    # UDUNITS-2 is a library for units, and `kcal/mol`, or `1` for a pure number, is how it writes them.
    if variable.get("unit") is not None:
        entry[f"{NS}unit"] = variable["unit"]
        entry[f"{NS}unitSystem"] = "UDUNITS-2"
    return entry


def _record_set(dataset: dict[str, Any], fields: list[dict[str, Any]], table: str) -> dict[str, Any]:
    """The entry for the table of one dataset, which Croissant calls a record set."""
    entry = {
        "@type": "cr:RecordSet",
        "@id": table,
        "name": table,
        f"{NS}dataset": dataset["id"],
        "field": fields,
    }
    # The title of a dataset says what one row of it is, and that is what the description is for.
    if dataset.get("title"):
        entry["description"] = str(dataset["title"]).strip()
    return entry


def _claim(r: dict[str, Any]) -> dict[str, Any]:
    """The entry for one claim and its verdict, made from what `claims.json` says about it."""
    low, high = low_and_high(r.get("claimed_range"))
    evidence = r.get("evidence", {})
    # Some methods, such as `roc_auc_difference`, ask whether `y` or a third column, the baseline, goes better with
    # `x`. Without its name, two claims about the same `x` and `y` would look the same and have different numbers.
    baseline = {"baseline": r["baseline"], "baselineUnit": r.get("baseline_unit")} if r.get("baseline") else {}
    return {
        "x": r["x"],
        "y": r["y"],
        "xUnit": r.get("x_unit"),
        **baseline,
        "yUnit": r.get("y_unit"),
        "crossDataset": r.get("cross_dataset"),
        "method": r["method"],
        "claimed": r.get("claimed"),
        "claimedRange": r.get("claimed_range"),
        # The two ends by name as well. JSON-LD reads a list as a set without an order and drops a null in it, so from
        # `claimedRange` alone a reader could not tell which end is open.
        "claimedLow": low,
        "claimedHigh": high,
        "estimate": r.get("estimate"),
        "ciLow": r.get("ci_lo"),
        "ciHigh": r.get("ci_hi"),
        # How many independent things the interval rests on, such as compounds. Not a unit of measurement.
        "nUnits": r.get("n_units"),
        "verdict": r["verdict"],
        "status": r["status"],
        "why": r["why"],
        "evidenceSource": evidence.get("source"),
        "evidenceLocator": evidence.get("locator"),
        "extractedBy": evidence.get("extracted_by"),
        "level": r.get("level"),
    }


def build(root: Path | str, claims_path: Path | None = None, out_dir: Path | str | None = None) -> dict[str, Any]:
    """The Croissant file of a project, as a dictionary.

    Parameters
    ----------
    root
        The folder with `context.toml`.
    claims_path
        The checked claims, by default `results/claims.json`. If there is no such file, the list of claims is empty.
    out_dir
        The folder where you are going to save the file, by default the project folder. A reader looks for the data
        from there. With the wrong folder the file still counts as valid, and nobody can load anything with it.

    Raises
    ------
    ProjectError
        If two files would get the same `@id`, or if the project has no name or two different licences.
    FileNotFoundError
        If a file that the project declares is not there.
    """
    root = Path(root)
    ctx = read_context(root)
    project, name = project_table(ctx), project_name(ctx)
    datasets = ctx.get("datasets", [])

    # A project that was not checked yet has no claims to publish.
    claims_file = claims_path or (root / "results/claims.json")
    claims = read_json(claims_file) if claims_file.is_file() else {"relationships": []}

    refuse_shared_ids(root, datasets)

    # The columns that each dataset declares.
    columns: dict[str, list[dict[str, Any]]] = {}
    for v in ctx.get("variables", []):
        columns.setdefault(v["dataset"], []).append(v)

    # Croissant keeps two lists, one for the files and one for the tables that are in them. A table points at the first
    # file of its dataset, so if there are several files, a reader only gets the rows of that one.
    files: list[dict[str, Any]] = []
    tables: list[dict[str, Any]] = []
    for d in datasets:
        files += [_file_object(root, rel, d, out_dir) for rel in d["files"]]
        # A table is named after its file. A second dataset on the same file adds its own id, or a reader would see one
        # table instead of two.
        table = f"{file_id(d['files'][0])}_records"
        if any(t["@id"] == table for t in tables):
            table += f"_{slug(d['id'])}"
        fields = [_field(root, v, d["files"], table) for v in columns.get(d["id"], [])]
        if fields:
            tables.append(_record_set(d, fields, table))

    # What the project does not say about itself is left out.
    about = {
        "license": project.get("license"),
        "version": project.get("version"),
        "datePublished": project.get("date_published"),
        "citation": project.get("citation"),
    }
    return _json_safe(
        {
            "@context": {**_CROISSANT_CONTEXT, "@language": "en", "cc": NS},
            "@type": "sc:Dataset",
            "conformsTo": "http://mlcommons.org/croissant/1.1",
            "name": name,
            "description": project.get("title", name),
            f"{NS}context": project.get("context", "").strip(),
            **{key: value for key, value in about.items() if value},
            "distribution": files,
            "recordSet": tables,
            # A claim over two tables only holds for the rows that could be paired. This says how many there were.
            f"{NS}joins": claims.get("joins", []),
            f"{NS}claims": [_claim(r) for r in claims["relationships"]],
        }
    )


def render(root: Path | str, out_dir: Path | str | None = None) -> str:
    """The Croissant file as text. `out_dir` is the folder where it goes, by default the project folder."""
    # `allow_nan=False` stops with an error if a number that JSON has no word for is still in there.
    return json.dumps(build(root, out_dir=out_dir), indent=2, allow_nan=False) + "\n"


@command
def main(argv: list[str] | None = None) -> int:
    """The command: write the file, and say in one line what is in it."""
    ap = argparse.ArgumentParser(
        prog="python -m claimcheck.croissant",
        description="Write the project as a Croissant file, for programs that load datasets.",
    )
    ap.add_argument("root", type=Path, nargs="?", default=Path.cwd(), help="the folder of the project (default: here)")
    ap.add_argument(
        "out", type=Path, nargs="?", help="the file to write (default: results/croissant.json in the project)"
    )
    a = ap.parse_args(argv)
    out = a.out or a.root / "results/croissant.json"
    d = build(a.root, out_dir=out.parent)
    atomic_write_text(out, json.dumps(d, indent=2, allow_nan=False) + "\n")
    claims = d[f"{NS}claims"]
    refuted = sum(1 for c in claims if c["verdict"] == "refuted")
    unver = sum(1 for c in claims if c["verdict"] == "unverifiable")
    n_fields = sum(len(rs["field"]) for rs in d["recordSet"])
    print(
        f"  {out}  —  {len(d['recordSet'])} record set(s), {n_fields} field(s), "
        f"{len(claims)} claim(s), {refuted} refuted, {unver} unverifiable"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
