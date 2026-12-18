"""Addenda, on small tables with visible answers."""
import numpy as np
import pytest

from LongHCPulse import Addenda, PPMSFit, Pulse


def pulse(sample_temperature=None, addenda_microjoule_per_kelvin=None):
    """A pulse whose header holds the given PPMS values (None: not in the header)."""
    fit = {}
    if sample_temperature is not None:
        fit["sample_temperature"] = sample_temperature
    if addenda_microjoule_per_kelvin is not None:
        fit["addenda_heat_capacity"] = addenda_microjoule_per_kelvin
    return Pulse(time=[0.0, 1.0], heater_power=[1e-9, 0.0], bath_temperature=0.1, field=0.0,
                 thermometer_resistance=[1000.0, 1000.0], ppms_fit=PPMSFit(**fit))


def test_interpolation():
    addenda = Addenda([1.0, 2.0], [10e-6, 30e-6])
    assert addenda(1.5) == pytest.approx(20e-6)
    assert addenda([1.0, 1.25]) == pytest.approx([10e-6, 15e-6])


def test_constant_outside_the_table():
    addenda = Addenda([1.0, 2.0], [10e-6, 30e-6])
    assert addenda(0.5) == 10e-6
    assert addenda(3.0) == 30e-6


def test_table_is_sorted_and_read_only():
    addenda = Addenda([2.0, 1.0], [30e-6, 10e-6])
    assert addenda.temperature.tolist() == [1.0, 2.0]
    assert addenda.heat_capacity.tolist() == [10e-6, 30e-6]
    with pytest.raises(ValueError):
        addenda.heat_capacity[0] = 0.0


def test_unusable_tables_are_reported():
    with pytest.raises(ValueError, match="temperature has 2 points but heat_capacity has 1"):
        Addenda([1.0, 2.0], [10e-6])


def test_from_pulses_converts_to_joule_per_kelvin():
    addenda = Addenda.from_pulses([pulse(2.0, 0.03), pulse(1.0, 0.01)])
    assert addenda.temperature.tolist() == [1.0, 2.0]
    assert addenda.heat_capacity == pytest.approx([0.01e-6, 0.03e-6])


def test_from_pulses_skips_pulses_without_a_value():
    plain = Pulse(time=[0.0, 1.0], heater_power=[1e-9, 0.0], bath_temperature=0.1, field=0.0,
                  recorded_temperature=[0.1, 0.1])  # no PPMS values at all
    pulses = [pulse(1.0, 0.01), pulse(1.5, None), pulse(None, 0.02), plain, pulse(2.0, 0.03)]
    addenda = Addenda.from_pulses(pulses)
    assert addenda.temperature.tolist() == [1.0, 2.0]


def test_from_pulses_without_any_value():
    with pytest.raises(ValueError, match="no pulse has an addenda heat capacity"):
        Addenda.from_pulses([pulse(1.0, None)])


def test_unknown_temperature_gives_nan():
    assert np.isnan(Addenda([1.0, 2.0], [10e-6, 30e-6])(np.nan))
