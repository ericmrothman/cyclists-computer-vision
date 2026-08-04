"""Shared crash-safe CSV rewrite helper.

`vision/events.py`'s incremental per-event writer already appends one row
at a time with an explicit `flush()`+`os.fsync()` after every write, so a
crash mid-run can lose at most the row currently being written, never
anything already on disk. But TWO separate code paths — `events.py`'s
own end-of-run `reconcile_dirty_rows()`, and `tools/review_tool/app.py`'s
`_write_rows()` (called on every single "Confirm" click) — instead
REWRITE THE ENTIRE `events.csv` FILE IN PLACE: `open(path, "w")` truncates
the file immediately, then streams new rows back in. If the process dies
(crash, OOM, force-quit, power loss) at any point between that truncation
and the final byte being written, the ENTIRE events.csv — every event ever
logged, not just the handful of rows either caller actually meant to
touch — is gone or corrupted. That's a strictly worse failure mode than
the one the incremental writer already went out of its way to avoid.

`write_rows_atomic()` closes that gap the standard way: write the new
content to a temp file in the SAME directory as the destination (so the
final rename is guaranteed to be on the same filesystem/volume), flush and
fsync it to make sure the bytes are actually durable, then `os.replace()`
it over the destination. `os.replace()` is atomic on both POSIX and
Windows — any process reading `path` at any instant either sees the
complete old file or the complete new one, never a partial write. Shared
by both callers so there's exactly one place this crash-safety guarantee
lives, rather than two independent (and easy to accidentally let drift
out of sync) implementations.
"""

import csv
import os
from pathlib import Path


class SchemaConflict(Exception):
    """Raised by `ensure_fieldnames` when a CSV on disk has columns the
    current schema doesn't know about AND those columns contain data.
    Dropping them would destroy it, and silently keeping them would put the
    file permanently out of sync with `CSV_FIELDNAMES`, so this is the one
    case a human has to look at."""


def ensure_fieldnames(path, fieldnames):
    """Bring an existing CSV's header in line with `fieldnames`, atomically,
    before anything appends to it. Returns `(added, removed)` — the column
    names gained and dropped — or `(None, None)` if the file doesn't exist
    or already matches exactly.

    **Why this exists.** `events.py`'s incremental writer appends with
    `csv.DictWriter(f, fieldnames=config.CSV_FIELDNAMES)` and only writes a
    header when the file doesn't exist yet. So when the schema gains a
    column, an append writes N+1 values under an N-column header and
    MISALIGNS every field after the insertion point — silently, with no
    error, for the rest of the run. This project has hit that twice
    (17->20 columns, then 20->22, docs/SPEC.md §3) and both times it was
    patched by a hand-run one-off migration, which only works if whoever
    changed the schema remembers to run it before the next pipeline run.
    Calling this at `EventLogger` construction makes the file's schema a
    property the code maintains rather than a thing a human remembers.

    Column ORDER matters as much as membership: a reordered header with the
    same names misaligns rows exactly as badly as a missing one, so this
    compares the full ordered list, not a set.

    Missing columns are safe to add (blank) and unknown EMPTY columns are
    safe to drop — that's a stale column the schema retired. An unknown
    column with data in it raises `SchemaConflict` instead: this function
    upgrades schemas, it doesn't get to decide that someone's data was
    disposable."""
    path = Path(path)
    if not path.exists():
        return None, None

    fieldnames = list(fieldnames)
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        existing = list(reader.fieldnames or [])
        if existing == fieldnames:
            return None, None
        rows = list(reader)

    removed = [c for c in existing if c not in fieldnames]
    populated = sorted(
        c for c in removed if any((row.get(c) or "").strip() for row in rows)
    )
    if populated:
        raise SchemaConflict(
            f"{path} has column(s) {populated} that are not in the current schema "
            f"but do contain data. Refusing to drop them. Either add them back to "
            f"CSV_FIELDNAMES or move/rename the file deliberately."
        )

    added = [c for c in fieldnames if c not in existing]
    # DictWriter fills a missing key with restval ("") on its own, but being
    # explicit keeps every row a complete dict for anything that reads these
    # in memory afterward.
    upgraded = [{c: row.get(c, "") for c in fieldnames} for row in rows]
    write_rows_atomic(path, fieldnames, upgraded)
    return added, removed


def write_rows_atomic(path, fieldnames, rows):
    """Atomically rewrite `path` (a CSV) to contain exactly `rows`, using
    `fieldnames` as the column order/header — see module docstring for
    why this is required for any FULL-FILE rewrite of events.csv (as
    opposed to the incremental per-row append path, which is already
    crash-safe on its own).

    `path` may be a str or Path. The temp file is created alongside it
    (same parent directory) specifically so `os.replace()` can never fail
    or fall back to a non-atomic copy due to crossing filesystems."""
    path = Path(path)
    tmp_path = path.with_name(f".{path.name}.tmp{os.getpid()}")

    with open(tmp_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())

    os.replace(tmp_path, path)
