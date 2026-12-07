"""A person's edits to a review-queue CSV, for the score and queue tests.

``edit_queue`` reads a queue (a byte-order mark is allowed) and writes it back with the cells set,
so a test holds the bytes a rescore must keep.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping
from pathlib import Path


def read_queue(path: Path) -> list[dict[str, str]]:
    """The queue's rows, as a spreadsheet's save of it would also read."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def edit_queue(
    path: Path,
    where: Mapping[str, str] | None = None,
    *,
    spreadsheet: bool = False,
    **cells: str,
) -> bytes:
    """Set ``cells`` in the rows whose columns equal ``where`` (default: the first row); return the bytes.

    With ``spreadsheet=True`` the file is saved with a byte-order mark, CRLF line endings, every
    field quoted, and booleans upper-cased, and nothing else changes when no ``cells`` are given.
    A queue holding only its header is saved with that header. This stylizes a spreadsheet's save;
    it does not reproduce what Excel or Sheets write. A cell the queue has no column for is refused,
    so a misspelled name cannot add one, and so are cells when no row matches ``where``.
    """
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        columns, rows = list(reader.fieldnames or []), list(reader)
    unknown = sorted(set(cells) - set(columns))
    if unknown:
        raise ValueError(f"{path.name} has no column {', '.join(unknown)}")
    chosen = rows[:1] if where is None else [r for r in rows if r.items() >= where.items()]
    if cells and not chosen:
        raise ValueError(f"no row of {path.name} matches {dict(where or {})}")
    for row in chosen:
        row.update(cells)
    if spreadsheet:
        rows = [{k: v.upper() if v in ("True", "False") else v for k, v in r.items()} for r in rows]
    with path.open("w", encoding="utf-8-sig" if spreadsheet else "utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            columns,
            quoting=csv.QUOTE_ALL if spreadsheet else csv.QUOTE_MINIMAL,
            lineterminator="\r\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    return path.read_bytes()
