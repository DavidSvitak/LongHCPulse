"""Reader for the puck calibration (``.cal``) file of the PPMS heat capacity option."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

_SECTION = re.compile(r"^\[(.+)\]$")
_CALIBRATION_FIELD = re.compile(r"^f(\d+)$")
# "Temp_ThRes13" is thermometer range 13 in zero field, "Temp_ThRes13f2" the
# same range at calibration field number 2.
_THERMOMETER_TABLE = re.compile(r"^Temp_ThRes\d+(?:f(\d+))?$")


@dataclass(frozen=True, eq=False)
class CalibrationTables:
    """The tables of a puck calibration, as written in the file.

    Each table has shape ``(2, N)``: row 0 is temperature in K, row 1 the
    calibrated quantity. Nothing is sorted, averaged or interpolated here.
    """

    #: W/K, thermal conductance of the platform wires. None if the file has no such table.
    wire_conductance: Optional[np.ndarray]
    #: Ohm, resistance of the platform heater. None if the file has no such table.
    heater_resistance: Optional[np.ndarray]
    #: Ohm, resistance of the platform thermometer for each calibration field
    #: in Oe, zero field first. All thermometer ranges are joined in file order.
    thermometer_resistance: Dict[float, np.ndarray]


def read_ppms_cal(path) -> CalibrationTables:
    """Read the wire conductance, heater and thermometer tables of a ``.cal`` file."""
    sections = _read_sections(path)

    fields = {0: 0.0}  # calibration field number -> field in Oe
    for name, lines in sections:
        if name == "CalibrationFields":
            for key, value in _entries(lines):
                match = _CALIBRATION_FIELD.match(key)
                if match:
                    fields[int(match.group(1))] = float(value)

    wire_conductance = heater_resistance = None
    thermometer_rows = {number: [] for number in fields}
    for name, lines in sections:
        if name == "Temp_Cond":
            wire_conductance = _as_table(_table_rows(name, lines))
        elif name == "Temp_HtrRes":
            heater_resistance = _as_table(_table_rows(name, lines))
        else:
            match = _THERMOMETER_TABLE.match(name)
            number = int(match.group(1) or 0) if match else None
            # A table for a field that the file never declares cannot be used.
            if number in thermometer_rows:
                thermometer_rows[number].extend(_table_rows(name, lines))

    return CalibrationTables(
        wire_conductance=wire_conductance,
        heater_resistance=heater_resistance,
        thermometer_resistance={
            fields[number]: _as_table(thermometer_rows[number]) for number in sorted(fields)
        },
    )


def _read_sections(path) -> List[Tuple[str, List[str]]]:
    """The ``[Name]`` sections of the file with their non-empty lines, in file order."""
    sections = []
    with open(path, encoding="cp1252", errors="replace") as file:
        for line in file:
            line = line.strip()
            match = _SECTION.match(line)
            if match:
                sections.append((match.group(1), []))
            elif line and sections:
                sections[-1][1].append(line)
    return sections


def _entries(lines):
    """The ``key=value`` lines of a section as (key, value) pairs."""
    for line in lines:
        key, separator, value = line.partition("=")
        if separator:
            yield key.strip(), value.strip()


def _table_rows(name: str, lines: List[str]) -> List[List[float]]:
    """The number rows of a table section: the ``Count`` lines after ``Count=``."""
    for index, (key, _, value) in enumerate(line.partition("=") for line in lines):
        if key.strip() == "Count":
            count = int(value)
            rows = lines[index + 1:index + 1 + count]
            if len(rows) != count:
                raise ValueError(f"[{name}] announces {count} rows but has {len(rows)}")
            return [[float(x) for x in row.strip(",").split(",")] for row in rows]
    return []


def _as_table(rows: List[List[float]]) -> np.ndarray:
    return np.array(rows, dtype=float).T if rows else np.empty((2, 0))
