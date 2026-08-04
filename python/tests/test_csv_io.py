"""Tests for vision/csv_io.py's atomic CSV rewrite helper.

See that module's docstring for the crash-safety rationale (temp file in
the same directory -> flush+fsync -> os.replace, so a crash mid-write can
never leave `events.csv` truncated/corrupted).
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from vision.csv_io import (  # noqa: E402
    SchemaConflict,
    ensure_fieldnames,
    write_rows_atomic,
)


FIELDNAMES = ["a", "b", "c"]


def _read(path):
    with open(path, "r", newline="") as f:
        return list(csv.DictReader(f))


def test_write_rows_atomic_writes_header_and_rows(tmp_path):
    path = tmp_path / "events.csv"
    rows = [{"a": "1", "b": "2", "c": "3"}, {"a": "4", "b": "5", "c": "6"}]

    write_rows_atomic(path, FIELDNAMES, rows)

    assert path.exists()
    written = _read(path)
    assert written == rows


def test_write_rows_atomic_overwrites_existing_file_completely(tmp_path):
    """A full rewrite must not merge with or append to whatever was
    already on disk — the whole point is that the new `rows` argument is
    the complete, authoritative content afterward."""
    path = tmp_path / "events.csv"
    write_rows_atomic(path, FIELDNAMES, [{"a": "old", "b": "old", "c": "old"}])

    new_rows = [{"a": "new1", "b": "new1", "c": "new1"},
                {"a": "new2", "b": "new2", "c": "new2"}]
    write_rows_atomic(path, FIELDNAMES, new_rows)

    written = _read(path)
    assert written == new_rows


def test_write_rows_atomic_leaves_no_temp_file_behind(tmp_path):
    path = tmp_path / "events.csv"
    write_rows_atomic(path, FIELDNAMES, [{"a": "1", "b": "2", "c": "3"}])

    leftover = [p for p in tmp_path.iterdir() if p.name != "events.csv"]
    assert leftover == []


def test_write_rows_atomic_handles_empty_rows_list(tmp_path):
    """Writing zero rows should still produce a valid (header-only) CSV,
    not raise or leave a missing/corrupt file."""
    path = tmp_path / "events.csv"
    write_rows_atomic(path, FIELDNAMES, [])

    assert path.exists()
    assert _read(path) == []


def test_write_rows_atomic_accepts_str_path(tmp_path):
    """`path` may be a plain str, not just a pathlib.Path — the module
    docstring's callers (events.py/review_tool) pass a Path, but the
    helper itself should be forgiving about the type."""
    path = str(tmp_path / "events.csv")
    write_rows_atomic(path, FIELDNAMES, [{"a": "1", "b": "2", "c": "3"}])

    assert Path(path).exists()


# --- ensure_fieldnames: the schema self-heal ----------------------------
#
# Why this exists at all: events.py appends with a DictWriter over
# config.CSV_FIELDNAMES and only writes a header when the file is new, so
# appending to a file written under an older schema misaligns every field
# after the first added column — silently, for the whole run. This project
# hit that twice (17->20, then 20->22 columns) and both times the fix was a
# hand-run migration that only works if someone remembers to run it.

def test_ensure_fieldnames_is_a_noop_when_already_current(tmp_path):
    path = tmp_path / "e.csv"
    write_rows_atomic(path, FIELDNAMES, [{"a": "1", "b": "2", "c": "3"}])
    assert ensure_fieldnames(path, FIELDNAMES) == (None, None)
    assert _read(path) == [{"a": "1", "b": "2", "c": "3"}]


def test_ensure_fieldnames_adds_a_new_column_blank(tmp_path):
    path = tmp_path / "e.csv"
    write_rows_atomic(path, ["a", "b"], [{"a": "1", "b": "2"}])
    added, removed = ensure_fieldnames(path, ["a", "b", "c"])
    assert (added, removed) == (["c"], [])
    assert _read(path) == [{"a": "1", "b": "2", "c": ""}]


def test_ensure_fieldnames_inserts_a_column_in_the_middle(tmp_path):
    """The dangerous case: a column added in the MIDDLE. Existing values must
    stay under their own headers rather than shifting by one."""
    path = tmp_path / "e.csv"
    write_rows_atomic(path, ["a", "c"], [{"a": "1", "c": "3"}])
    ensure_fieldnames(path, ["a", "b", "c"])
    assert _read(path) == [{"a": "1", "b": "", "c": "3"}]


def test_ensure_fieldnames_reorders_a_same_membership_header(tmp_path):
    """Order matters as much as membership — a reordered header misaligns
    appended rows exactly as badly as a missing column, so a set comparison
    would be a bug here."""
    path = tmp_path / "e.csv"
    write_rows_atomic(path, ["c", "b", "a"], [{"a": "1", "b": "2", "c": "3"}])
    ensure_fieldnames(path, FIELDNAMES)
    with open(path, newline="") as f:
        assert next(csv.reader(f)) == FIELDNAMES
    assert _read(path) == [{"a": "1", "b": "2", "c": "3"}]


def test_ensure_fieldnames_drops_an_empty_retired_column(tmp_path):
    path = tmp_path / "e.csv"
    write_rows_atomic(path, ["a", "b", "c", "gone"], [{"a": "1", "b": "2", "c": "3", "gone": ""}])
    added, removed = ensure_fieldnames(path, FIELDNAMES)
    assert (added, removed) == ([], ["gone"])
    assert _read(path) == [{"a": "1", "b": "2", "c": "3"}]


def test_ensure_fieldnames_refuses_to_drop_a_populated_unknown_column(tmp_path):
    """This function upgrades schemas; it does not get to decide someone's
    data was disposable."""
    path = tmp_path / "e.csv"
    write_rows_atomic(
        path, ["a", "b", "c", "precious"],
        [{"a": "1", "b": "2", "c": "3", "precious": "keep me"}],
    )
    with pytest.raises(SchemaConflict) as excinfo:
        ensure_fieldnames(path, FIELDNAMES)
    assert "precious" in str(excinfo.value)
    # And the file is untouched.
    with open(path, newline="") as f:
        assert next(csv.reader(f)) == ["a", "b", "c", "precious"]


def test_ensure_fieldnames_ignores_a_missing_file(tmp_path):
    assert ensure_fieldnames(tmp_path / "nope.csv", FIELDNAMES) == (None, None)


def test_ensure_fieldnames_preserves_every_row(tmp_path):
    path = tmp_path / "e.csv"
    rows = [{"a": str(i), "b": "x"} for i in range(50)]
    write_rows_atomic(path, ["a", "b"], rows)
    ensure_fieldnames(path, ["a", "b", "c"])
    out = _read(path)
    assert len(out) == 50
    assert [r["a"] for r in out] == [str(i) for i in range(50)]
