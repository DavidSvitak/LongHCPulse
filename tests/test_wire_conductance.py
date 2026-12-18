"""WireConductance, on small tables with visible answers."""
import numpy as np
import pytest

import reference
from LongHCPulse import WireConductance
from LongHCPulse.io import CalibrationTables, read_ppms_cal

# Conductance proportional to temperature: K = 10 T between 1 K and 4 K.
# The integral from a to b is then 5 (b^2 - a^2).
PROPORTIONAL = ([1.0, 2.0, 4.0], [10.0, 20.0, 40.0])
# Rises from 0 to 2 over the first kelvin, then stays at 2.
KINKED = ([0.0, 1.0, 2.0], [0.0, 2.0, 2.0])


def test_interpolation():
    wire = WireConductance(*PROPORTIONAL)
    assert wire(1.5) == 15.0
    assert wire(3.0) == 30.0
    assert wire([1.0, 2.0, 4.0]).tolist() == [10.0, 20.0, 40.0]


def test_constant_outside_the_table():
    wire = WireConductance(*PROPORTIONAL)
    assert wire(0.5) == 10.0
    assert wire(5.0) == 40.0


@pytest.mark.parametrize("lower, upper, expected", [
    (1.0, 2.0, 15.0),      # one table interval
    (1.0, 4.0, 75.0),      # the whole table
    (1.5, 3.0, 33.75),     # starts and ends inside intervals
    (2.5, 3.0, 13.75),     # inside one interval
    (0.0, 1.0, 10.0),      # below the table: constant 10
    (4.0, 6.0, 80.0),      # above the table: constant 40
    (0.0, 6.0, 165.0),     # 10 + 75 + 80
    (3.0, 3.0, 0.0),
])
def test_integral(lower, upper, expected):
    wire = WireConductance(*PROPORTIONAL)
    assert wire.integral(lower, upper) == pytest.approx(expected)
    assert wire.integral(upper, lower) == pytest.approx(-expected)


def test_integral_of_a_kinked_table():
    wire = WireConductance(*KINKED)
    assert wire.integral(0.0, 2.0) == pytest.approx(1.0 + 2.0)
    # 0.5..1: trapezoid with sides 1 and 2. 1..1.5: rectangle of height 2.
    assert wire.integral(0.5, 1.5) == pytest.approx(0.75 + 1.0)


def test_integral_on_the_example_table_agrees_with_a_direct_sum():
    wire = WireConductance.from_calibration(read_ppms_cal(reference.CAL_FILE))
    table = wire.temperature
    # Pairs of limits from below the table to above it, in either order.
    random = np.random.default_rng(seed=1)
    limits = random.uniform(0.5 * table[0], 1.2 * table[-1], size=(2000, 2))
    # A few pairs that end exactly on table temperatures.
    limits[:5] = [(table[3], table[9]), (table[9], table[3]), (table[0], table[-1]),
                  (table[4], table[5]), (table[7], table[7])]
    expected = []
    for lower, upper in limits:
        low, high = min(lower, upper), max(lower, upper)
        # Between these temperatures the interpolated curve is straight, so
        # the areas of the trapezoids between them add up to the integral.
        corners = np.concatenate(([low], table[(table > low) & (table < high)], [high]))
        area = np.sum(0.5 * (wire(corners)[1:] + wire(corners)[:-1]) * np.diff(corners))
        expected.append(area if upper >= lower else -area)
    assert wire.integral(limits[:, 0], limits[:, 1]) == pytest.approx(expected, rel=1e-12)
    one_by_one = [wire.integral(lower, upper) for lower, upper in limits]
    assert one_by_one == pytest.approx(expected, rel=1e-12)


def test_integral_accepts_arrays():
    wire = WireConductance(*PROPORTIONAL)
    assert wire.integral(1.0, [1.0, 2.0, 4.0]) == pytest.approx([0.0, 15.0, 75.0])
    assert wire.integral([1.0, 2.0], [2.0, 4.0]) == pytest.approx([15.0, 60.0])
    assert np.ndim(wire.integral(1.0, 2.0)) == 0


def test_unknown_temperature_gives_nan():
    wire = WireConductance(*PROPORTIONAL)
    assert np.isnan(wire(np.nan))
    assert np.isnan(wire.integral(1.0, np.nan))
    assert np.isnan(wire.integral(np.nan, 2.0))


def test_single_point_is_a_constant_conductance():
    wire = WireConductance([2.0], [7.0])
    assert wire(1.0) == 7.0
    assert wire.integral(1.0, 4.0) == pytest.approx(21.0)


def test_table_is_sorted_and_read_only():
    wire = WireConductance([4.0, 1.0, 2.0], [40.0, 10.0, 20.0])
    assert wire.temperature.tolist() == [1.0, 2.0, 4.0]
    assert wire.conductance.tolist() == [10.0, 20.0, 40.0]
    with pytest.raises(ValueError):
        wire.conductance[0] = 99.0


def test_rescaling_makes_a_new_object():
    # The correction of the example notebooks, applied without changing the original.
    wire = WireConductance(*PROPORTIONAL)
    rescaled = WireConductance(wire.temperature, 0.5 * wire.conductance)
    assert rescaled(3.0) == 15.0
    assert wire(3.0) == 30.0


@pytest.mark.parametrize("temperature, conductance, message", [
    ([1.0, 2.0], [10.0], "temperature has 2 points but conductance has 1"),
    ([], [], "empty"),
    ([1.0, np.nan], [10.0, 20.0], "temperature contains NaN"),
    ([[1.0, 2.0]], [[10.0, 20.0]], "one-dimensional"),
])
def test_unusable_tables_are_reported(temperature, conductance, message):
    with pytest.raises(ValueError, match=message):
        WireConductance(temperature, conductance)


def test_from_calibration():
    calibration = CalibrationTables(
        wire_conductance=np.array(PROPORTIONAL), heater_resistance=None,
        thermometer_resistance={})
    assert WireConductance.from_calibration(calibration)(3.0) == 30.0


def test_from_calibration_without_the_table():
    calibration = CalibrationTables(
        wire_conductance=None, heater_resistance=None, thermometer_resistance={})
    with pytest.raises(ValueError, match="no wire conductance table"):
        WireConductance.from_calibration(calibration)
