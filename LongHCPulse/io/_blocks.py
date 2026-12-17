"""The pulse block structure shared by the PPMS and the plain file formats.

Both formats store each pulse as a header between two marker lines, followed
by the data lines of that pulse::

    BEGIN:PULSE:PARAMS
    Key=value
    ...
    END:PULSE:PARAMS
    data line
    ...
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

BEGIN = "BEGIN:PULSE:PARAMS"
END = "END:PULSE:PARAMS"


def group_pulses(
    lines: Iterable[Tuple[str, Optional[List[str]]]]
) -> List[Tuple[Dict[str, str], List[List[str]]]]:
    """Group a stream of lines into ``(params, data rows)`` per pulse.

    Each line is given as ``(label, values)``. ``label`` is the text that can
    be a marker or a ``Key=value`` header entry. ``values`` holds the fields
    of the line if it can be a data line, and None if it cannot (a comment).
    Anything before the first BEGIN marker is ignored.
    """
    blocks = []
    params = rows = None
    in_header = False
    for label, values in lines:
        if label == BEGIN:
            params, rows = {}, []
            blocks.append((params, rows))
            in_header = True
        elif label == END:
            in_header = False
        elif params is None:
            continue
        elif in_header:
            key, separator, value = label.partition("=")
            if separator:
                params[key.strip()] = value.strip()
        elif values is not None:
            rows.append(values)
    return blocks


def number(params: Dict[str, str], key: str) -> float:
    """The header value as a float, or NaN if the header has no such key."""
    return float(params[key]) if key in params else float("nan")
