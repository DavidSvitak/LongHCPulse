"""Reader for the plain text format, for data not taken on a PPMS.

Each pulse is a header followed by its data lines::

    BEGIN:PULSE:PARAMS
    NBinsOn=128         (points with the heater on)
    NBinsOff=128        (points with the heater off)
    SystemTemp=0.09     (bath temperature in K)
    Field=1000          (applied field in Oe)
    END:PULSE:PARAMS
    time (s), sample temperature (K), heater power (W)
    ...

The heater power must be 0 on the cooling curve; that is how heating and
cooling points are told apart.
"""
from __future__ import annotations

from typing import List

from ..pulse import Pulse
from ._blocks import group_pulses, number

_TIME, _TEMPERATURE, _POWER = range(3)


def read_plain(path) -> List[Pulse]:
    """Read every pulse of a plain-format file, in file order."""
    with open(path) as file:
        lines = [(text, text.split(",")) for text in (line.strip() for line in file) if text]

    pulses = []
    for params, rows in group_pulses(lines):
        for row in rows:
            if len(row) < 3:
                raise ValueError(
                    "expected 'time, temperature, heater power' but found %r" % ",".join(row))
        pulses.append(Pulse(
            time=[float(row[_TIME]) for row in rows],
            heater_power=[float(row[_POWER]) for row in rows],
            recorded_temperature=[float(row[_TEMPERATURE]) for row in rows],
            bath_temperature=number(params, "SystemTemp"),
            field=number(params, "Field"),
            params=params,
        ))
    return pulses
