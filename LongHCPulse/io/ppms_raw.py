"""Reader for the ``.raw`` file of the PPMS heat capacity option."""
from __future__ import annotations

from typing import List

from ..pulse import PPMSFit, Pulse
from ._blocks import group_pulses, number
from .multivu import read_multivu

# Positions of the columns in the [Data] section of a .raw file:
# Time Stamp, Comment, Therm Res, Platform Temp, Heater Power, ...
_TIME, _COMMENT, _RESISTANCE, _TEMPERATURE, _POWER = range(5)


def read_ppms_raw(path) -> List[Pulse]:
    """Read every pulse of a PPMS heat capacity ``.raw`` file, in file order."""
    lines = []
    for fields in read_multivu(path).rows:
        comment = fields[_COMMENT].strip() if len(fields) > _COMMENT else ""
        # Pulse headers and instrument messages are written in the comment
        # column; a data line has an empty comment.
        is_data = comment == "" and len(fields) > _POWER
        lines.append((comment, fields if is_data else None))

    pulses = []
    for params, rows in group_pulses(lines):
        pulses.append(Pulse(
            time=[float(row[_TIME]) for row in rows],
            heater_power=[float(row[_POWER]) for row in rows],
            thermometer_resistance=[float(row[_RESISTANCE]) for row in rows],
            recorded_temperature=[float(row[_TEMPERATURE]) for row in rows],
            bath_temperature=number(params, "SystemTemp"),
            field=number(params, "Field"),
            ppms_fit=PPMSFit(
                sample_temperature=number(params, "SampleTemp"),
                temperature_rise=number(params, "TempRise"),
                sample_heat_capacity=number(params, "SampHC"),
                addenda_heat_capacity=number(params, "AddendaHC"),
                wire_conductance=number(params, "ThermCondWire"),
            ),
            params=params,
        ))
    return pulses
