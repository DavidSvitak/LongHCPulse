"""Records produced by the file readers in :mod:`LongHCPulse.io`."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

_NAN = float("nan")


@dataclass(frozen=True)
class PPMSFit:
    """What the PPMS software itself derived from a pulse.

    These are the results of its own (semi-adiabatic) analysis, copied from
    the pulse header in the units of the file. NaN marks a value the header
    did not contain.
    """

    sample_temperature: float = _NAN  # K, "SampleTemp"
    temperature_rise: float = _NAN  # K, "TempRise"
    sample_heat_capacity: float = _NAN  # microJ/K, "SampHC"
    addenda_heat_capacity: float = _NAN  # microJ/K, "AddendaHC"
    wire_conductance: float = _NAN  # W/K, "ThermCondWire"


@dataclass(frozen=True, eq=False)
class Pulse:
    """One heat pulse: the points recorded with the heater on, then off.

    The arrays hold all points in file order and are read-only. Use
    :attr:`heater_on` to separate the heating curve from the cooling curve.
    """

    time: np.ndarray  # s
    heater_power: np.ndarray  # W
    bath_temperature: float  # K, temperature of the puck
    field: float  # Oe, as recorded (not rounded)
    #: Ohm. None for formats that only store temperature.
    thermometer_resistance: Optional[np.ndarray] = None
    #: K, as stored in the file. For PPMS long pulses this value is inaccurate
    #: and the temperature has to be recomputed from thermometer_resistance.
    recorded_temperature: Optional[np.ndarray] = None
    ppms_fit: Optional[PPMSFit] = None
    #: Every "Key=value" entry of the pulse header, as text.
    params: Dict[str, str] = dataclasses.field(default_factory=dict)

    def __post_init__(self):
        if self.thermometer_resistance is None and self.recorded_temperature is None:
            raise ValueError("a pulse needs thermometer_resistance or recorded_temperature")
        for name in ("time", "heater_power", "thermometer_resistance", "recorded_temperature"):
            values = getattr(self, name)
            if values is None:
                continue
            array = np.array(values, dtype=float)
            if array.ndim != 1:
                raise ValueError(f"{name} must be one-dimensional")
            if len(array) != len(self.time):
                raise ValueError(
                    f"{name} has {len(array)} points but time has {len(self.time)}")
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        object.__setattr__(self, "params", dict(self.params))

    def __len__(self):
        return len(self.time)

    @property
    def heater_on(self) -> np.ndarray:
        """Boolean mask: True for the heating curve, False for the cooling curve."""
        return self.heater_power != 0
