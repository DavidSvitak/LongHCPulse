"""The Pulse record."""
import numpy as np
import pytest

from LongHCPulse import Pulse


def make_pulse(**changes):
    values = dict(
        time=[0.0, 1.0, 2.0, 3.0],
        heater_power=[2e-9, 2e-9, 0.0, 0.0],
        thermometer_resistance=[900.0, 800.0, 850.0, 890.0],
        bath_temperature=0.1,
        field=0.0,
    )
    values.update(changes)
    return Pulse(**values)


def test_heater_on_separates_heating_from_cooling():
    pulse = make_pulse()
    assert pulse.heater_on.tolist() == [True, True, False, False]
    assert pulse.time[pulse.heater_on].tolist() == [0.0, 1.0]
    assert pulse.time[~pulse.heater_on].tolist() == [2.0, 3.0]
    assert len(pulse) == 4


def test_arrays_are_read_only():
    pulse = make_pulse()
    with pytest.raises(ValueError):
        pulse.time[0] = 99.0


def test_input_is_copied():
    time = np.array([0.0, 1.0, 2.0, 3.0])
    pulse = make_pulse(time=time)
    time[0] = 99.0
    assert pulse.time[0] == 0.0


def test_columns_must_have_equal_length():
    with pytest.raises(ValueError, match="heater_power has 3 points but time has 4"):
        make_pulse(heater_power=[2e-9, 0.0, 0.0])


def test_needs_resistance_or_temperature():
    with pytest.raises(ValueError, match="thermometer_resistance or recorded_temperature"):
        make_pulse(thermometer_resistance=None)
    pulse = make_pulse(thermometer_resistance=None, recorded_temperature=[0.1, 0.2, 0.15, 0.11])
    assert pulse.thermometer_resistance is None
