"""The calorimeter: platform thermometer, wires to the bath, and addenda.

Each class wraps one calibration table and answers one question about it.
The tables cannot be changed once the object exists; build a new object to
use different values.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isnan
from typing import Dict, Mapping, Tuple

import numpy as np
from scipy.interpolate import CubicSpline


def _table(x, y, x_name: str, y_name: str) -> Tuple[np.ndarray, np.ndarray]:
    """Two matching one-dimensional arrays, sorted by ``x`` and read-only."""
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError(f"{x_name} and {y_name} must be one-dimensional")
    if len(x) != len(y):
        raise ValueError(f"{x_name} has {len(x)} points but {y_name} has {len(y)}")
    if len(x) == 0:
        raise ValueError(f"{x_name} and {y_name} are empty")
    if np.isnan(x).any():
        raise ValueError(f"{x_name} contains NaN")
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    x.setflags(write=False)
    y.setflags(write=False)
    return x, y


def merge_close_points(temperature, resistance, absolute: float = 0.005,
                       relative: float = 0.005) -> np.ndarray:
    """Average calibration points that repeat nearly the same temperature.

    A puck calibration measures each temperature more than once and stores
    overlapping thermometer ranges, so its table holds several points at
    nearly the same temperature. A point joins the point before it if their
    temperatures differ by at most ``absolute`` (in K) or by at most the
    fraction ``relative``. Each point is compared with its neighbour, so a
    run of closely spaced points ends up as one point.

    Returns an array of shape ``(2, N)`` sorted by temperature: row 0 is the
    mean temperature and row 1 the mean resistance of each group.
    """
    temperature, resistance = _table(temperature, resistance, "temperature", "resistance")
    step = np.diff(temperature)
    joins_previous = (step <= absolute) | (step / temperature[1:] <= relative)
    edges = np.concatenate(([0], np.flatnonzero(~joins_previous) + 1, [len(temperature)]))
    groups = list(zip(edges[:-1], edges[1:]))
    return np.array([[np.mean(values[start:stop]) for start, stop in groups]
                     for values in (temperature, resistance)])


class Thermometer:
    """The platform thermometer: converts its resistance to temperature.

    ``tables`` maps each calibration field in Oe to a table of shape
    ``(2, N)``, with temperature in K in row 0 and resistance in Ohm in row 1.

    At a calibration field the temperature is a natural cubic spline in
    resistance, which also extrapolates beyond the table. Between two
    calibration fields the temperature is interpolated linearly in field.
    Below the lowest and above the highest calibration field, the calibration
    of that field is used. Only the size of the field matters, not its sign.
    """

    def __init__(self, tables: Mapping[float, np.ndarray]):
        if len(tables) == 0:
            raise ValueError("a thermometer needs at least one calibration table")
        self._tables = {}
        self._splines = []
        for field in sorted(tables):
            if not field >= 0:
                raise ValueError(f"calibration field {field!r} is not a positive number or zero")
            temperature, resistance = tables[field]
            resistance, temperature = _table(resistance, temperature, "resistance", "temperature")
            if len(resistance) < 2:
                raise ValueError(f"the calibration at {field:g} Oe needs at least 2 points")
            if np.any(np.diff(resistance) == 0):
                raise ValueError(
                    f"the calibration at {field:g} Oe has two points with the same resistance")
            self._splines.append(
                CubicSpline(resistance, temperature, bc_type="natural", extrapolate=True))
            table = np.array(_table(temperature, resistance, "temperature", "resistance"))
            table.setflags(write=False)
            self._tables[float(field)] = table
        self._fields = np.array(list(self._tables))

    @classmethod
    def from_calibration(cls, calibration, absolute: float = 0.005,
                         relative: float = 0.005) -> "Thermometer":
        """From the thermometer tables of a puck calibration.

        ``calibration`` is the result of :func:`LongHCPulse.io.read_ppms_cal`.
        Repeated calibration points are averaged first, see
        :func:`merge_close_points` for ``absolute`` and ``relative``.
        """
        return cls({field: merge_close_points(table[0], table[1], absolute, relative)
                    for field, table in calibration.thermometer_resistance.items()})

    @property
    def fields(self) -> Tuple[float, ...]:
        """The calibration fields in Oe, in increasing order."""
        return tuple(self._tables)

    @property
    def tables(self) -> Dict[float, np.ndarray]:
        """The calibration table of each field, sorted by temperature."""
        return dict(self._tables)

    def temperature(self, resistance, field: float = 0.0):
        """Temperature in K for a thermometer resistance in Ohm.

        ``resistance`` is a number or an array. ``field`` is the magnetic
        field in Oe in which all of it was measured, as one number.
        """
        resistance = np.asarray(resistance, dtype=float)
        field = abs(float(field))
        fields = self._fields
        if isnan(field):
            result = np.full(resistance.shape, np.nan)
        elif field <= fields[0]:
            result = self._splines[0](resistance)
        elif field >= fields[-1]:
            result = self._splines[-1](resistance)
        else:
            upper = int(np.searchsorted(fields, field, side="right"))
            lower = upper - 1
            below = self._splines[lower](resistance)
            above = self._splines[upper](resistance)
            slope = (above - below) / (fields[upper] - fields[lower])
            result = slope * (field - fields[lower]) + below
        return result[()]  # a number for a single resistance, an array otherwise

    def __repr__(self):
        return f"Thermometer(fields={self.fields} Oe)"


@dataclass(frozen=True, eq=False)
class WireConductance:
    """Thermal conductance of the wires that link the platform to the bath.

    Linear interpolation of a table of temperature in K against conductance
    in W/K. Outside the table the conductance of the nearest end is used.
    """

    temperature: np.ndarray  # K, increasing
    conductance: np.ndarray  # W/K

    def __post_init__(self):
        temperature, conductance = _table(
            self.temperature, self.conductance, "temperature", "conductance")
        object.__setattr__(self, "temperature", temperature)
        object.__setattr__(self, "conductance", conductance)
        # Area under the curve in each table interval.
        intervals = 0.5 * (conductance[:-1] + conductance[1:]) * np.diff(temperature)
        object.__setattr__(self, "_intervals", intervals)

    @classmethod
    def from_calibration(cls, calibration) -> "WireConductance":
        """From the result of :func:`LongHCPulse.io.read_ppms_cal`."""
        if calibration.wire_conductance is None:
            raise ValueError("the calibration has no wire conductance table")
        return cls(calibration.wire_conductance[0], calibration.wire_conductance[1])

    def __call__(self, temperature):
        """Conductance in W/K at ``temperature`` (a number or an array, in K)."""
        return np.interp(temperature, self.temperature, self.conductance)

    def integral(self, lower, upper):
        """Integral of the conductance from temperature ``lower`` to ``upper``, in W.

        This is the heat that flows through the wires per second when the
        bath is at ``lower`` and the platform at ``upper``. It is negative if
        ``upper`` is the smaller of the two. Numbers and arrays are accepted.
        """
        lower = np.asarray(lower, dtype=float)
        upper = np.asarray(upper, dtype=float)
        area = self._area(np.minimum(lower, upper), np.maximum(lower, upper))
        return np.where(upper < lower, -area, area)[()]

    def _area(self, start, stop):
        """Area under the interpolated conductance from ``start`` up to ``stop``.

        The pieces are added one after the other, going up in temperature.
        They all have the same sign, so the result stays accurate when
        ``start`` and ``stop`` are close together.
        """
        table_t, table_k = self.temperature, self.conductance
        # With no table temperature in between, the curve is one straight piece.
        one_piece = 0.5 * (self(start) + self(stop)) * (stop - start)
        if one_piece.size == 0:
            return one_piece
        # Otherwise the table temperatures first .. last lie in between.
        first = np.searchsorted(table_t, start, side="right")
        last = np.searchsorted(table_t, stop, side="left") - 1
        in_between = last >= first
        low = np.minimum(first, len(table_t) - 1)  # valid indices also where
        high = np.maximum(last, 0)                 # nothing lies in between
        # From start to the first table temperature,
        pieces = 0.5 * (self(start) + table_k[low]) * (table_t[low] - start)
        # then the whole table intervals up to the last one,
        for interval in range(int(np.min(first)), int(np.max(last))):
            covered = (first <= interval) & (interval < last)
            pieces = pieces + np.where(covered, self._intervals[interval], 0.0)
        # then from the last table temperature to stop.
        pieces = pieces + 0.5 * (table_k[high] + self(stop)) * (stop - table_t[high])
        return np.where(in_between, pieces, one_piece)


@dataclass(frozen=True, eq=False)
class Addenda:
    """Heat capacity of the empty platform, including the grease.

    It is subtracted from the measured total to leave the sample. Linear
    interpolation of a table of temperature in K against heat capacity in
    J/K. Outside the table the value of the nearest end is used.
    """

    temperature: np.ndarray  # K, increasing
    heat_capacity: np.ndarray  # J/K

    def __post_init__(self):
        temperature, heat_capacity = _table(
            self.temperature, self.heat_capacity, "temperature", "heat_capacity")
        object.__setattr__(self, "temperature", temperature)
        object.__setattr__(self, "heat_capacity", heat_capacity)

    @classmethod
    def from_pulses(cls, pulses) -> "Addenda":
        """The addenda values that the PPMS stored with the pulses.

        For every pulse the PPMS looks up its own addenda measurement at the
        sample temperature of that pulse and writes the value into the pulse
        header. Pulses without that value are left out.
        """
        points = []
        for pulse in pulses:
            fit = pulse.ppms_fit
            if fit is None or isnan(fit.sample_temperature) or isnan(fit.addenda_heat_capacity):
                continue
            # The file gives microJ/K.
            points.append((fit.sample_temperature, fit.addenda_heat_capacity * 1e-6))
        if not points:
            raise ValueError("no pulse has an addenda heat capacity")
        temperature, heat_capacity = zip(*points)
        return cls(temperature, heat_capacity)

    def __call__(self, temperature):
        """Addenda heat capacity in J/K at ``temperature`` (a number or an array, in K)."""
        return np.interp(temperature, self.temperature, self.heat_capacity)
