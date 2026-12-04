"""Atomic file writing helpers using only the Python standard library.

Prevents concurrent readers (such as the live HTTP dashboard server or MCP tools)
from observing truncated or half-written JSON, TOML, HTML, Turtle, CSV, or PNG
files while a pipeline step is writing.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path


def atomic_write_bytes(path: Path | str, data: bytes) -> Path:
    """Write `data` to a sibling temporary file, fsync, and atomically replace `path`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def atomic_write_text(path: Path | str, text: str, encoding: str = "utf-8") -> Path:
    """Encode `text` and atomically replace `path`."""
    return atomic_write_bytes(path, text.encode(encoding))
