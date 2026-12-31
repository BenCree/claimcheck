"""What all modules do in the same way: read `context.toml`, write a file, and end a command after a mistake.

A file is always replaced as a whole. Somebody who reads it at the same moment, such as the dashboard or an MCP tool,
gets the old one or the new one, and never half of it.
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
import secrets
import shutil
import sys
import tomllib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from claimcheck.exceptions import ProjectError


def read_context(root: Path | str) -> dict[str, Any]:
    """What `context.toml` in the folder `root` says, as a dictionary.

    It raises `ProjectError` if there is no such file, if it is not TOML, if the datasets or the claims are not written
    as blocks with two brackets, or if a dataset has no `id`. All other mistakes are for `claimcheck.validate` to find.
    """
    path = Path(root) / "context.toml"
    try:
        doc = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ProjectError(
            f"there is no {path}. Name the folder of a project, or start one: python -m claimcheck.scaffold"
        ) from None
    except ValueError as e:
        raise ProjectError(f"{path} is not valid TOML: {e}") from None
    # In TOML, [[datasets]] starts one block of a list, and [datasets] is a single table. The two are easily mixed up.
    for name in ("datasets", "relationships"):
        if not isinstance(doc.get(name, []), list):
            raise ProjectError(
                f"{path} has [{name}]. Write [[{name}]] with two brackets, because there can be several"
            )
    if not all(d.get("id") for d in doc.get("datasets", [])):
        raise ProjectError(f"{path} has a [[datasets]] block without an `id`, so no claim can name it")
    return doc


def read_json(path: Path | str) -> Any:
    """What a JSON file holds. A damaged one is a `ProjectError` that names the file."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError as e:
        raise ProjectError(f"{path} is not valid JSON: {e}") from None


def low_and_high(claimed_range: object) -> tuple[Any, Any]:
    """The two ends of a `claimed_range`, or None twice if it is not a list of two.

    The verdict of such a claim already says what is wrong with it, so this does not complain.
    """
    if isinstance(claimed_range, list) and len(claimed_range) == 2:
        return claimed_range[0], claimed_range[1]
    return None, None


def command(main: Callable[..., int]) -> Callable[..., int]:
    """Let `main` end with one line and exit status 2 if the project has a mistake or a file cannot be used.

    Any other error keeps its traceback, because that helps to find the bug.
    """

    @functools.wraps(main)
    def run(*args: Any, **kwargs: Any) -> int:
        try:
            return main(*args, **kwargs)
        except (ProjectError, OSError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2

    return run


def atomic_write_bytes(path: Path | str, data: bytes) -> Path:
    """Write `data` into a new file, and put that in the place of `path` in one step.

    A file that was there before keeps its permissions.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # The new file goes into the same folder, because a file can only take the place of another one in one step if both
    # are on the same disk. It is not made with `tempfile`: only the owner can read those files, so nobody else on a
    # shared computer could open a result.
    tmp_path = target.with_name(f".{target.name}.{secrets.token_hex(4)}.tmp")
    try:
        with open(tmp_path, "xb") as fh:
            fh.write(data)
            # Wait until the data are on the disk. Otherwise a power cut could leave an empty file with the right name.
            fh.flush()
            os.fsync(fh.fileno())
        if target.exists():
            shutil.copymode(target, tmp_path)
        os.replace(tmp_path, target)
    # This includes Ctrl-C, so that no half of a file stays behind.
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def atomic_write_text(path: Path | str, text: str, encoding: str = "utf-8") -> Path:
    """Put `text` in the place of what `path` holds, in one step."""
    return atomic_write_bytes(path, text.encode(encoding))


@contextlib.contextmanager
def only_writer(folder: Path | str) -> Iterator[None]:
    """Let one process at a time work in `folder`. Every other one that asks for it waits until the block ends.

    Without this, two agents that read a file, change it and write it back can undo each other's change. Do not put
    one inside another for the same folder, because the inner one would wait for the outer one forever. The lock ends
    with the process, and leaves no file behind.
    """
    handle = None
    # Windows has no `fcntl`, and some network file systems cannot lock a folder. Then the work goes on without a lock.
    try:
        import fcntl

        handle = os.open(folder, os.O_RDONLY)
        fcntl.flock(handle, fcntl.LOCK_EX)
    except (ImportError, OSError):
        pass
    try:
        yield
    finally:
        if handle is not None:
            os.close(handle)
