"""Load the data files that `context.toml` declares, and join two datasets by a key.

Three things can go wrong here without anybody noticing, so each is checked.

A file can change. If a rule of the workflow made it (`origin = "computed"`), Snakemake has a record of that. If a
person put it there (`origin = "manual"`), nothing does, and somebody can replace it with a newer one without a trace.
So a manual dataset declares where it comes from, when it was fetched, and its sha256 checksum. `load` compares the
checksum every time, and a file that does not fit stops the run.

A value can be read under the wrong name. That happens when a row has more cells than the header, or when two columns
have the same name and different values. `load` refuses such a table.

A join can make up rows. If ten rows on each side have the same key, joining them gives a hundred pairs, and nobody
measured any of them. `join` refuses a key that repeats. It also counts the rows that found no partner, because a
verdict about half of the data should say so.
"""

from __future__ import annotations

import csv
import hashlib
from collections import Counter
from pathlib import Path

from claimcheck.exceptions import DatasetError

__all__ = [
    "COMPUTED",
    "LEVELS",
    "LEVEL_RANK",
    "MANUAL",
    "REAL",
    "REFERENCE",
    "TEST_CASE",
    "TOY",
    "DatasetError",
    "canonical_level",
    "join",
    "load",
    "sha256",
]

#: The two origins of a dataset: a rule of the workflow made it, or a person put it there.
COMPUTED, MANUAL = "computed", "manual"

#: How close a dataset is to a real question, from the furthest to the closest. `canonical_level` explains each.
TOY, TEST_CASE, REFERENCE, REAL = "toy", "test_case", "reference", "real"
LEVELS = (TOY, TEST_CASE, REFERENCE, REAL)

#: The same order as numbers. A claim about two datasets gets the lower level of the two.
LEVEL_RANK = {TOY: 0, TEST_CASE: 1, REFERENCE: 2, REAL: 3}


def canonical_level(val: str | None) -> str | None:
    """The level of a dataset in its proper spelling, or None if it declares none.

    - `toy`: made-up data, or a model that can be solved exactly.
    - `test_case`: a simple case with a known outcome, to see whether a method works at all.
    - `reference`: a benchmark whose measured answers are already published.
    - `real`: a campaign that asks something nobody has measured yet.

    Capitals make no difference, and a space or a hyphen can stand for the underscore.

    Raises
    ------
    DatasetError
        If it is none of the four.

    Examples
    --------
    >>> canonical_level("Test case")
    'test_case'
    """
    if val is None:
        return None
    normalized = str(val).strip().lower().replace(" ", "_").replace("-", "_")
    if normalized == "testcase":
        normalized = TEST_CASE
    if normalized not in LEVELS:
        raise DatasetError(
            f"unknown verification level {val!r}. Must be one of: {', '.join(LEVELS)} "
            f"(toy: known numerical model or synthetic data; "
            f"test_case: simpler version with known outcome testing method; "
            f"reference: retrospective experimental benchmark; "
            f"real: prospective campaign)"
        )
    return normalized


#: What a manual dataset has to declare. Without a source nobody can fetch or cite it, without a date nobody knows
#: which version it was, and without the checksum nobody notices that the file was replaced.
_MANUAL_REQUIRED = ("source", "retrieved", "sha256")


def sha256(p: Path) -> str:
    """The sha256 checksum of a file, as 64 hexadecimal digits."""
    h = hashlib.sha256()
    # One megabyte at a time, so that a large file does not have to fit into the memory.
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(root: Path | str, spec: dict) -> dict:
    """Read one dataset, and make sure that it is what `context.toml` says.

    Parameters
    ----------
    root
        The folder with `context.toml`.
    spec
        One `[[datasets]]` block of it. A manual one has a single checksum, so it can name only one file.

    Returns
    -------
    dict
        `rows` holds all rows of all files, each as a dictionary from column to text. The other keys are the `id`,
        `origin` and `level` of the dataset, the block itself as `spec`, and the checksum of each file in `digests`.

    Raises
    ------
    DatasetError
        If the block has no `id`, no `files`, no valid `origin` or an unknown `level`, or if a manual one lacks its
        source, date or checksum, or names several files. Also if a file is missing or is not a CSV in UTF-8, if a
        manual file does not have the declared checksum, if two columns have one name and different values, if a row
        has more cells than the header, or if there are no rows at all.
    """
    root = Path(root)
    did = spec.get("id")
    if not did:
        raise DatasetError("a dataset has no `id`, so nothing can refer to it")
    origin = spec.get("origin")
    if origin not in (COMPUTED, MANUAL):
        raise DatasetError(
            f"dataset {did!r} declares origin {origin!r}; it must be "
            f"'{COMPUTED}' (a rule in this workflow made it) or '{MANUAL}' "
            f"(a person put it there). There is no default, because the two "
            f"need different evidence and guessing would pick the weaker one."
        )

    files = spec.get("files")
    if not isinstance(files, list) or not files:
        raise DatasetError(f'dataset {did!r} has no list of `files`. Write files = ["..."], also for a single one')
    # A file that is listed twice is read once.
    files = list(dict.fromkeys(files))

    # For a file that a person put there, what `context.toml` says about it is the only record there is.
    if origin == MANUAL:
        missing = [k for k in _MANUAL_REQUIRED if not spec.get(k)]
        if missing:
            raise DatasetError(
                f"dataset {did!r} is manually imported and does not declare "
                f"{', '.join(missing)}. Snakemake knows nothing about a file no "
                f"rule produced, so these are the only record there is."
            )
        if len(files) > 1:
            raise DatasetError(
                f"dataset {did!r} is manually imported and names {len(files)} files, but it has one sha256. "
                f"Give each file a [[datasets]] block of its own"
            )

    # The rows of all files become one table.
    rows: list[dict] = []
    for rel in files:
        p = root / rel
        if not p.is_file():
            raise DatasetError(f"dataset {did!r} names {rel}, which is not in {root.resolve()}")
        if origin == MANUAL:
            actual = sha256(p)
            if actual != spec["sha256"]:
                raise DatasetError(
                    f"dataset {did!r}: {rel} is not the file that was checked "
                    f"in.\n  declared sha256 {spec['sha256']}\n"
                    f"  actual   sha256 {actual}\n"
                    f"  If the new file is the right one, put the actual sha256 in context.toml. "
                    f"If not, bring the old file back."
                )
        # Some programs, Excel among them, put an invisible mark at the start of a CSV. `utf-8-sig` takes it off, or it
        # would be a part of the first column's name.
        try:
            with p.open(newline="", encoding="utf-8-sig") as fh:
                table = csv.DictReader(fh)
                # A header like "id, value" has a column `value`, without the space.
                names = [name.strip() for name in table.fieldnames or []]
                # A joined table can hold the same column twice. That is fine while both say the same, so the second
                # one gets a name of its own, and every row compares them. A comma at the end of the header makes
                # columns without a name, and no claim can be about those.
                twins = {}
                for i, name in enumerate(names):
                    if name and name in names[:i]:
                        names[i] = f"{name} (column {i + 1})"
                        twins[names[i]] = name
                table.fieldnames = names
                for row in table:
                    for twin, name in twins.items():
                        # The second one says nothing if its cell is empty, or if the row ends before it.
                        if (other := (row.pop(twin) or "").strip()) and other != (row[name] or "").strip():
                            raise DatasetError(
                                f"dataset {did!r}: line {table.line_num} of {rel} has different values in two columns "
                                f"named {name!r}, so nothing says which one a claim means. Rename one of them."
                            )
                    # Cells beyond the last column have no name, and DictReader puts them under None.
                    if any(row.pop(None, [])):
                        raise DatasetError(
                            f"dataset {did!r}: line {table.line_num} of {rel} has more cells than the header, "
                            f"so its values would be read under the wrong names. A decimal comma does this, "
                            f"and so does a comma in a text without quotes."
                        )
                    rows.append(row)
        except (UnicodeDecodeError, csv.Error) as e:
            raise DatasetError(f"dataset {did!r}: {rel} is not a CSV file in UTF-8: {e}") from None

    if not rows:
        raise DatasetError(f"dataset {did!r} has a header and no rows")
    level = canonical_level(spec.get("level"))
    return {
        "id": did,
        "origin": origin,
        "level": level,
        "rows": rows,
        "spec": spec,
        "digests": {rel: sha256(root / rel) for rel in files},
    }


def join(left: dict, right: dict, key: str) -> tuple[list[tuple[dict, dict]], dict]:
    """Pair up the rows of two datasets that have the same value in the column `key`.

    Parameters
    ----------
    left, right
        Two datasets, as `load` returns them.
    key
        A column that both have. Every row needs a value in it, and no value may come twice in one dataset.

    Returns
    -------
    pairs : list
        The pairs as (left row, right row). Empty if the join is refused.
    report : dict
        How many rows each side has. `refused` says why the join was refused, or is None. If it was not, there are
        also the numbers of rows with and without a partner.
    """
    lrows, rrows = left["rows"], right["rows"]
    report: dict = {
        "key": key,
        "left": left["id"],
        "right": right["id"],
        "n_left": len(lrows),
        "n_right": len(rrows),
        "refused": None,
    }

    for ds in (left, right):
        without = sum(not str(r.get(key) or "").strip() for r in ds["rows"])
        if without == len(ds["rows"]):
            report["refused"] = f"{ds['id']} has no column {key!r}, so the two cannot be lined up at all"
            return [], report
        # A dataset can have several files, so the column can be missing in only some of the rows. Two rows without a
        # key would look like a pair.
        if without:
            report["refused"] = (
                f"{without} of {len(ds['rows'])} row(s) of {ds['id']} have no {key!r}, "
                f"so nothing says which rows they belong with"
            )
            return [], report

    # A key that repeats is refused, because it would make pairs that nobody measured.
    for name, ds in (("left", left), ("right", right)):
        dupes = [k for k, n in Counter(r[key] for r in ds["rows"]).items() if n > 1]
        if dupes:
            report["refused"] = (
                f"{ds['id']} has {len(dupes)} repeated value(s) of {key!r} "
                f"(e.g. {dupes[0]!r}). Joining on it would multiply rows into "
                f"pairs that were never measured together. Deduplicate the key, "
                f"or join on something that identifies a row."
            )
            report[f"n_duplicate_keys_{name}"] = len(dupes)
            return [], report

    index = {r[key]: r for r in rrows}
    pairs = [(row, index[row[key]]) for row in lrows if row[key] in index]
    report |= {
        "n_matched": len(pairs),
        "n_left_unmatched": len(lrows) - len(pairs),
        "n_right_unmatched": len(rrows) - len(pairs),
        # The share of the left rows that have a partner. If it is low the join is still fine, but the verdict is about
        # that part of the data only.
        "coverage": round(len(pairs) / max(len(lrows), 1), 4),
    }
    return pairs, report
