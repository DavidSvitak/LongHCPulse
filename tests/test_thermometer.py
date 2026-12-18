"""Thermometer and merge_close_points, on small tables with visible answers."""
import numpy as np
import pytest

import reference
from LongHCPulse import Thermometer
from LongHCPulse.calorimeter import merge_close_points
from LongHCPulse.io import CalibrationTables, read_ppms_cal

# Resistance falls by 100 Ohm per kelvin: T = 5 - R/100.
ZERO_FIELD = ([1.0, 2.0, 3.0, 4.0], [400.0, 300.0, 200.0, 100.0])
# In 1000 Oe the same resistance means a temperature 1 K higher.
IN_FIELD = ([2.0, 3.0, 4.0, 5.0], [400.0, 300.0, 200.0, 100.0])


def test_between_calibration_points():
    thermometer = Thermometer({0.0: ZERO_FIELD})
    assert thermometer.temperature(250.0) == pytest.approx(2.5)


def test_calibration_points_are_reproduced():
    # A curved calibration: resistance halves when temperature doubles.
    temperatures = [1.0, 2.0, 4.0, 8.0]
    resistances = [800.0, 400.0, 200.0, 100.0]
    thermometer = Thermometer({0.0: (temperatures, resistances)})
    assert thermometer.temperature(resistances) == pytest.approx(temperatures)


def test_outside_the_table_the_spline_continues():
    thermometer = Thermometer({0.0: ZERO_FIELD})
    assert thermometer.temperature(50.0) == pytest.approx(4.5)
    assert thermometer.temperature(450.0) == pytest.approx(0.5)


def test_number_in_number_out_and_array_in_array_out():
    thermometer = Thermometer({0.0: ZERO_FIELD})
    assert np.ndim(thermometer.temperature(250.0)) == 0
    many = thermometer.temperature(np.array([[350.0, 250.0], [150.0, 100.0]]))
    assert many == pytest.approx(np.array([[1.5, 2.5], [3.5, 4.0]]))


def test_order_of_the_table_rows_does_not_matter():
    shuffled = ([3.0, 1.0, 4.0, 2.0], [200.0, 400.0, 100.0, 300.0])
    assert Thermometer({0.0: shuffled}).temperature(250.0) == pytest.approx(2.5)


@pytest.mark.parametrize("field, expected", [
    (0.0, 2.5),
    (1000.0, 3.5),
    (500.0, 3.0),     # halfway between the two calibration fields
    (250.0, 2.75),
    (2000.0, 3.5),    # above the highest calibration field: that calibration is used
    (-500.0, 3.0),    # only the size of the field matters
])
def test_field_dependence(field, expected):
    thermometer = Thermometer({0.0: ZERO_FIELD, 1000.0: IN_FIELD})
    assert thermometer.temperature(250.0, field) == pytest.approx(expected)


def test_fields_are_sorted():
    thermometer = Thermometer({1000.0: IN_FIELD, 0.0: ZERO_FIELD})
    assert thermometer.fields == (0.0, 1000.0)
    assert thermometer.temperature(250.0, 0.0) == pytest.approx(2.5)


def test_tables_are_returned_sorted_by_temperature():
    shuffled = ([3.0, 1.0, 4.0, 2.0], [200.0, 400.0, 100.0, 300.0])
    tables = Thermometer({0.0: shuffled}).tables
    assert tables[0.0].tolist() == [[1.0, 2.0, 3.0, 4.0], [400.0, 300.0, 200.0, 100.0]]
    with pytest.raises(ValueError):
        tables[0.0][0, 0] = 9.0  # read-only


def test_unknown_field_and_unknown_resistance_give_nan():
    thermometer = Thermometer({0.0: ZERO_FIELD, 1000.0: IN_FIELD})
    assert np.isnan(thermometer.temperature(250.0, np.nan))
    assert np.isnan(thermometer.temperature([250.0, 150.0], np.nan)).all()
    assert np.isnan(thermometer.temperature(np.nan, 500.0))


@pytest.mark.parametrize("tables, message", [
    ({}, "at least one calibration table"),
    ({0.0: ([1.0], [400.0])}, "at least 2 points"),
    ({0.0: ([1.0, 2.0, 3.0], [400.0, 300.0, 300.0])}, "same resistance"),
    ({0.0: ([1.0, 2.0], [400.0, 300.0, 200.0])}, "resistance has 3 points but temperature has 2"),
    ({-1000.0: ZERO_FIELD}, "calibration field"),
])
def test_unusable_tables_are_reported(tables, message):
    with pytest.raises(ValueError, match=message):
        Thermometer(tables)


# --- merge_close_points -----------------------------------------------------

def test_repeated_points_are_averaged():
    # Each temperature was measured twice, 2 mK and 4 mK apart.
    merged = merge_close_points([1.000, 1.002, 2.000, 2.004], [100.0, 102.0, 50.0, 54.0])
    assert merged == pytest.approx(np.array([[1.001, 2.002], [101.0, 52.0]]))


def test_points_are_sorted_first():
    merged = merge_close_points([2.004, 1.000, 2.000, 1.002], [54.0, 100.0, 50.0, 102.0])
    assert merged == pytest.approx(np.array([[1.001, 2.002], [101.0, 52.0]]))


def test_distance_can_be_absolute_or_relative():
    temperatures = [100.0, 100.4, 200.0]  # 0.4 K apart, which is 0.4 %
    resistances = [10.0, 12.0, 5.0]
    merged = merge_close_points(temperatures, resistances)  # 5 mK or 0.5 %
    assert merged == pytest.approx(np.array([[100.2, 200.0], [11.0, 5.0]]))
    kept_apart = merge_close_points(temperatures, resistances, relative=0.001)
    assert kept_apart.tolist() == [temperatures, resistances]


def test_a_run_of_close_points_becomes_one_point():
    # 1.000 and 1.008 are further apart than 5 mK, but each point is within
    # 5 mK of its neighbour.
    merged = merge_close_points([1.000, 1.004, 1.008], [30.0, 20.0, 10.0])
    assert merged == pytest.approx(np.array([[1.004], [20.0]]))


def test_distinct_points_are_all_kept():
    merged = merge_close_points([1.0, 2.0, 3.0], [30.0, 20.0, 10.0])
    assert merged.tolist() == [[1.0, 2.0, 3.0], [30.0, 20.0, 10.0]]


# --- from a calibration file --------------------------------------------------

def test_from_calibration_averages_repeated_points():
    calibration = CalibrationTables(
        wire_conductance=None,
        heater_resistance=None,
        thermometer_resistance={
            0.0: np.array([[1.000, 1.002, 2.0, 3.0, 4.0], [401.0, 399.0, 300.0, 200.0, 100.0]]),
            1000.0: np.array(IN_FIELD),
        },
    )
    thermometer = Thermometer.from_calibration(calibration)
    assert thermometer.fields == (0.0, 1000.0)
    assert thermometer.tables[0.0] == pytest.approx(
        np.array([[1.001, 2.0, 3.0, 4.0], [400.0, 300.0, 200.0, 100.0]]))


def test_example_calibration():
    calibration = read_ppms_cal(reference.CAL_FILE)
    thermometer = Thermometer.from_calibration(calibration)
    assert thermometer.fields == tuple(calibration.thermometer_resistance)
    for field, (temperature, resistance) in thermometer.tables.items():
        # Resistance falls with temperature over the whole table ...
        assert np.all(np.diff(resistance) < 0)
        # ... and at each calibration field the table itself is returned.
        assert thermometer.temperature(resistance, field) == pytest.approx(temperature)
        # The highest temperature of this file was measured once, so it is
        # not averaged with anything and ends the table unchanged.
        assert temperature[-1] == calibration.thermometer_resistance[field][0].max()
