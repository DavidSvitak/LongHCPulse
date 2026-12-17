"""Reader for the text container written by Quantum Design MultiVu.

MultiVu data files (the PPMS heat capacity ``.raw`` and ``.dat`` files, MPMS
``.dat`` files, ...) share one outer layout::

    [Header]
    lines describing the file
    [Data]
    Column Title (unit),Column Title (unit),...
    value,value,...

This module only splits that layout into its parts. What the columns and
rows mean is left to the reader of each specific file type.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

_HEADER_MARK = "[Header]"
_DATA_MARK = "[Data]"


@dataclass(frozen=True)
class MultiVuFile:
    header: List[str]  #: lines of the [Header] section
    columns: List[str]  #: column titles of the [Data] section
    rows: List[List[str]]  #: the comma-separated text fields of each data line


def read_multivu(path) -> MultiVuFile:
    """Split a MultiVu file into header lines, column titles and data rows.

    A file without a ``[Data]`` marker is read as data rows only, so that
    files stripped of their header still load.
    """
    # MultiVu runs on Windows and writes single-byte text. Only the header
    # and comments can contain non-ASCII characters; the numbers never do.
    with open(path, encoding="cp1252", errors="replace") as file:
        lines = [line.rstrip("\n") for line in file]

    data_start = next((i for i, line in enumerate(lines) if line.strip() == _DATA_MARK), None)
    if data_start is None:
        header, columns, data_lines = [], [], lines
    else:
        header = [line for line in lines[:data_start] if line.strip() != _HEADER_MARK]
        columns = lines[data_start + 1].split(",") if data_start + 1 < len(lines) else []
        data_lines = lines[data_start + 2:]

    rows = [line.split(",") for line in data_lines if line.strip()]
    return MultiVuFile(header=header, columns=columns, rows=rows)
