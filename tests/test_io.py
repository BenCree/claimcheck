"""How files are written: whole, and readable by the same people as a file that `open` makes."""

from __future__ import annotations

import pytest

from claimcheck._io import atomic_write_text


def test_a_colleague_can_read_a_result_and_a_private_file_stays_private(tmp_path):
    """Python's `tempfile` makes files that only their owner can read, and a result must not end up like that."""
    usual, new, private = (tmp_path / name for name in ("usual", "new", "private"))
    usual.write_text("a")
    private.write_text("a")
    private.chmod(0o600)
    atomic_write_text(new, "b")
    atomic_write_text(private, "b")
    assert new.stat().st_mode == usual.stat().st_mode and private.stat().st_mode & 0o777 == 0o600
    assert (new.read_text(), private.read_text()) == ("b", "b")


def test_a_write_that_fails_leaves_the_old_file_and_no_other(tmp_path, monkeypatch):
    (tmp_path / "result").write_text("old")
    monkeypatch.setattr("os.replace", lambda *a: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(OSError, match="disk"):
        atomic_write_text(tmp_path / "result", "new")
    assert [p.name for p in tmp_path.iterdir()] == ["result"] and (tmp_path / "result").read_text() == "old"
