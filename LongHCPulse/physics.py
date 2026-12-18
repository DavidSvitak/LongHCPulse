"""Heat capacity from long heat pulses.

While the platform warms up or cools down, its heat balance is

    C(T) dT/dt = P - (heat that flows through the wires to the bath)

with P the heater power. Every recorded point therefore gives one value of
the heat capacity C at the temperature T of that point. The method is
described in https://doi.org/10.1007/s10909-018-2042-9.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Union

import numpy as np

from .pulse import Pulse


@dataclass(frozen=True)
class HCOptions:
    """Settings of :func:`heat_capacity`.

    A cut that is set to None is not applied.
    """

    #: Number of points in the moving average of the temperature (odd).
    smoothing_points: int = 5
    #: Share S of the wire conductance at the bath temperature that is added
    #: to the heat flow as S K(Tb) (T - Tb), with Tb the bath temperature.
    static_offset: float = 0.1

    # Points close to the bath temperature Tb are discarded:
    #: where (T - Tb) / Tb is below this value
    min_relative_rise: Optional[float] = 0.1
    #: where T - Tb is below this value in K
    min_rise: Optional[float] = 0.025

    # Points close to the highest temperature Tmax of the pulse are discarded,
    # where (Tmax - T) / (Tmax - Tb) is below the value:
    #: at the end of the heating curve
    top_cut_heating: Optional[float] = 0.06
    #: at the start of the cooling curve
    top_cut_cooling: Optional[float] = 0.15

    # Points at the two ends of a curve are always discarded. The derivative
    # needs two neighbours on each side, so each number is at least 2.
    discard_first_heating: int = 5
    discard_first_cooling: int = 2
    discard_last: int = 3

    # Measurement errors that enter the uncertainty of the heat capacity:
    bath_temperature_error: float = 1e-4  # K
    sample_temperature_error: float = 3e-5  # K
    heater_power_error: float = 1e-13  # W, on the heating curve only
    #: error of the static offset as a fraction of it
    static_offset_relative_error: float = 0.1

    def __post_init__(self):
        if self.smoothing_points < 1 or self.smoothing_points % 2 == 0:
            raise ValueError(
                f"smoothing_points must be a positive odd number, not {self.smoothing_points!r}")
        for name in ("discard_first_heating", "discard_first_cooling", "discard_last"):
            if getattr(self, name) < 2:
                raise ValueError(f"{name} must be at least 2, not {getattr(self, name)!r}")


@dataclass(frozen=True, eq=False)
class HCCurve:
    """Heat capacity along the heating or the cooling curve of one pulse.

    All arrays have one entry per recorded point and are read-only. Where a
    point was discarded, ``heat_capacity`` and ``uncertainty`` are NaN.
    """

    time: np.ndarray  # s
    temperature: np.ndarray  # K, after the moving average
    rate: np.ndarray  # K/s, dT/dt (negative while cooling)
    heat_capacity: np.ndarray  # J/K, or J/(K mol) if a sample was given
    uncertainty: np.ndarray  # same unit as heat_capacity

    def __post_init__(self):
        for name in ("time", "temperature", "rate", "heat_capacity", "uncertainty"):
            array = np.array(getattr(self, name), dtype=float)
            array.setflags(write=False)
            object.__setattr__(self, name, array)

    def __len__(self):
        return len(self.time)


@dataclass(frozen=True, eq=False)
class HCResult:
    """The heat capacity obtained from one pulse."""

    pulse: Pulse  # the pulse it was computed from
    heating: HCCurve
    cooling: HCCurve


def moving_average(values, points: int) -> np.ndarray:
    """Centred moving average over ``points`` points (an odd number).

    Near the two ends, where the full window does not fit, the largest
    centred window that fits is used. The first and the last value are
    therefore returned unchanged.
    """
    values = np.asarray(values, dtype=float)
    if points < 1 or points % 2 == 0:
        raise ValueError(f"points must be a positive odd number, not {points!r}")
    count, half = len(values), points // 2
    if count >= points:
        averaged = np.convolve(values, np.ones(points) / points, mode="same")
    else:
        averaged = np.empty(count)  # every point is near an end
    for i in range(min(half, (count + 1) // 2)):
        averaged[i] = np.mean(values[:2 * i + 1])
        averaged[count - 1 - i] = np.mean(values[count - 2 * i - 1:])
    return averaged


def heat_capacity(pulses, *, wire, addenda, thermometer=None, sample=None,
                  wire_error: Union[float, Callable] = 4e-10,
                  options: Optional[HCOptions] = None) -> List[HCResult]:
    """Heat capacity at every point of the given pulses.

    Parameters
    ----------
    pulses
        The pulses, for example from :func:`LongHCPulse.io.read_ppms_raw`.
    wire
        The :class:`~LongHCPulse.WireConductance` of the calorimeter.
    addenda
        The :class:`~LongHCPulse.Addenda` to subtract. With None nothing is
        subtracted and the result is the heat capacity of platform and sample
        together.
    thermometer
        The :class:`~LongHCPulse.Thermometer`. It is needed for pulses that
        hold thermometer resistance. Pulses without resistance are taken at
        their recorded temperature.
    sample
        A :class:`~LongHCPulse.Sample`. With it the result is per mole of
        sample, in J/(K mol). Without it the result is in J/K.
    wire_error
        Uncertainty of the wire conductance in W/K: a number, or a function
        of temperature.
    options
        The :class:`HCOptions`. The defaults are used if it is left out.

    Returns one :class:`HCResult` per pulse, in the order of ``pulses``.
    """
    options = HCOptions() if options is None else options
    return [_one_pulse(pulse, wire, addenda, thermometer, sample, wire_error, options)
            for pulse in pulses]


def _one_pulse(pulse, wire, addenda, thermometer, sample, wire_error, options) -> HCResult:
    if pulse.thermometer_resistance is None:
        temperature = pulse.recorded_temperature
    elif thermometer is None:
        raise ValueError("a pulse holds thermometer resistance: "
                         "give the thermometer that converts it to temperature")
    else:
        temperature = np.asarray(
            thermometer.temperature(pulse.thermometer_resistance, pulse.field), dtype=float)

    heating = pulse.heater_on
    # The pulse is hottest at its last point with the heater on.
    top = temperature[heating][-1] if heating.any() else np.nan
    curves = [
        _one_curve(pulse.time[points], temperature[points], pulse.heater_power[points],
                   pulse.bath_temperature, top, is_heating,
                   wire, addenda, sample, wire_error, options)
        for points, is_heating in ((heating, True), (~heating, False))
    ]
    return HCResult(pulse=pulse, heating=curves[0], cooling=curves[1])


def _one_curve(time, recorded_temperature, power, bath, top, is_heating,
               wire, addenda, sample, wire_error, options) -> HCCurve:
    count = len(time)
    offset = options.static_offset
    temperature = moving_average(recorded_temperature, options.smoothing_points)
    rate = np.full(count, np.nan)
    capacity = np.full(count, np.nan)
    uncertainty = np.full(count, np.nan)

    j = np.arange(2, count - 2)  # the points with two neighbours on each side
    with np.errstate(divide="ignore", invalid="ignore"):
        if len(j) > 0:
            # Five-point derivative; the points are taken to be evenly spaced in time.
            step = time[j] - time[j - 1]
            rate[j] = ((8.0 * (temperature[j + 1] - temperature[j - 1])
                        - (temperature[j + 2] - temperature[j - 2])) / (12.0 * step))

            rise = temperature[j] - bath
            wire_at_bath = wire(bath)
            flow = wire.integral(bath, temperature[j]) + wire_at_bath * rise * offset
            value = (-flow + power[j]) / rate[j]
            if addenda is not None:
                value = value - addenda(temperature[j])
            capacity[j] = value

            # Uncertainty: the errors of the measured quantities, added in quadrature.
            conductance_error = wire_error(temperature[j]) if callable(wire_error) else wire_error
            offset_error = offset * options.static_offset_relative_error
            variance = (
                # bath temperature
                ((1 - offset) * wire_at_bath * options.bath_temperature_error) ** 2
                # wire conductance
                + ((1 + offset) * rise * conductance_error) ** 2
                # heater power
                + (options.heater_power_error if is_heating else 0.0) ** 2
                # static offset
                + (wire_at_bath * rise * offset_error) ** 2
                # sample temperature, through the heat flow and through the
                # derivative (65/72 comes from the five-point formula)
                + ((wire(temperature[j]) + offset * wire_at_bath) ** 2
                   + 65 * value ** 2 / (72 * step ** 2)) * options.sample_temperature_error ** 2
            )
            uncertainty[j] = np.abs(1 / rate[j] * np.sqrt(variance))

        discard = np.zeros(count, dtype=bool)
        first = options.discard_first_heating if is_heating else options.discard_first_cooling
        discard[:first] = True
        discard[max(count - options.discard_last, 0):] = True
        if options.min_relative_rise is not None:
            discard |= (temperature - bath) / bath < options.min_relative_rise
        if options.min_rise is not None:
            discard |= temperature - bath < options.min_rise
        top_cut = options.top_cut_heating if is_heating else options.top_cut_cooling
        if top_cut is not None:
            discard |= (top - temperature) / (top - bath) < top_cut

    capacity[discard] = np.nan
    uncertainty[np.isnan(capacity)] = np.nan
    if sample is not None:
        capacity = sample.per_mole(capacity)
        uncertainty = sample.per_mole(uncertainty)
    return HCCurve(time=time, temperature=temperature, rate=rate,
                   heat_capacity=capacity, uncertainty=uncertainty)
