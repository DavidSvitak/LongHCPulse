"""heat_capacity(), on simulated pulses whose heat capacity is known."""
import dataclasses

import numpy as np
import pytest

import reference
from LongHCPulse import (Addenda, HCOptions, Pulse, Sample, Thermometer, WireConductance,
                         heat_capacity)
from LongHCPulse.io import read_plain, read_ppms_raw
from LongHCPulse.physics import moving_average

# --- a pulse that relaxes exponentially ------------------------------------------
#
# A sample with constant heat capacity C, linked to the bath by wires of
# constant conductance K, obeys  C dT/dt = P - (1 + S) K (T - bath),
# where S is the static offset. The temperature then approaches its final
# value exponentially with the time constant C / ((1 + S) K) = 20 s for S = 0.
C = 2e-6        # J/K
K = 1e-7        # W/K
BATH = 1.0      # K
POWER = 2e-8    # W, which raises the temperature by P/K = 0.2 K
STEP = 0.25     # s
POINTS = 400    # per curve: 100 s, five time constants

WIRE = WireConductance([BATH], [K])  # one point: the same conductance everywhere

# Nothing is discarded except the points at the ends of each curve, and the
# temperature is used as it is.
NO_CUTS = HCOptions(smoothing_points=1, static_offset=0.0, min_relative_rise=None,
                    min_rise=None, top_cut_heating=None, top_cut_cooling=None)


def relaxation(offset=0.0):
    time_constant = C / ((1 + offset) * K)
    rise = POWER / ((1 + offset) * K)
    t = STEP * np.arange(POINTS)
    heating = BATH + rise * (1 - np.exp(-t / time_constant))
    # The first cooling point is one step after the last heating point.
    cooling = BATH + (heating[-1] - BATH) * np.exp(-(t + STEP) / time_constant)
    return Pulse(time=np.concatenate([t, t[-1] + STEP + t]),
                 heater_power=np.concatenate([np.full(POINTS, POWER), np.zeros(POINTS)]),
                 recorded_temperature=np.concatenate([heating, cooling]),
                 bath_temperature=BATH, field=0.0)


def kept(curve):
    """Indices of the points that were not discarded."""
    return np.flatnonzero(np.isfinite(curve.heat_capacity)).tolist()


def test_constant_heat_capacity_is_recovered():
    result, = heat_capacity([relaxation()], wire=WIRE, addenda=None, options=NO_CUTS)
    # Only the ends are missing: 5 points and 3 points of the heating curve,
    # 2 points and 3 points of the cooling curve.
    assert kept(result.heating) == list(range(5, POINTS - 3))
    assert kept(result.cooling) == list(range(2, POINTS - 3))
    for curve in (result.heating, result.cooling):
        np.testing.assert_allclose(curve.heat_capacity[kept(curve)], C, rtol=1e-6)


def test_static_offset():
    result, = heat_capacity([relaxation(offset=0.1)], wire=WIRE, addenda=None,
                            options=dataclasses.replace(NO_CUTS, static_offset=0.1))
    for curve in (result.heating, result.cooling):
        np.testing.assert_allclose(curve.heat_capacity[kept(curve)], C, rtol=1e-6)


def test_smoothing_does_not_change_the_result_away_from_the_ends():
    result, = heat_capacity([relaxation()], wire=WIRE, addenda=None,
                            options=dataclasses.replace(NO_CUTS, smoothing_points=5))
    for curve in (result.heating, result.cooling):
        np.testing.assert_allclose(curve.heat_capacity[5:POINTS - 5], C, rtol=1e-6)


def test_default_options_keep_the_reliable_part_of_each_curve():
    # static_offset is 0 to match the simulated pulse, everything else is default.
    options = HCOptions(static_offset=0.0)
    result, = heat_capacity([relaxation()], wire=WIRE, addenda=None, options=options)
    top = result.pulse.recorded_temperature[POINTS - 1]
    for curve, top_cut in ((result.heating, 0.06), (result.cooling, 0.15)):
        np.testing.assert_allclose(curve.heat_capacity[kept(curve)], C, rtol=1e-6)
        temperature = curve.temperature[kept(curve)]
        assert len(temperature) > 20
        assert np.all(temperature - BATH >= 0.1 * BATH)          # 10 % above the bath
        assert np.all(top - temperature >= top_cut * (top - BATH))


def test_heat_capacity_and_conductance_that_depend_on_temperature():
    # Heat the sample at a steady 0.01 K/s. If the wires conduct K(T) = k T
    # and the sample has C(T) = c0 + c1 T, the heater has to supply
    #   P = C(T) dT/dt + k (T^2 - bath^2) / 2.
    k, c0, c1, rate = 1e-7, 1e-6, 3e-6, 0.01
    time = np.arange(0.0, 40.0, 0.5)
    temperature = BATH + rate * time
    power = (c0 + c1 * temperature) * rate + k * (temperature ** 2 - BATH ** 2) / 2
    pulse = Pulse(time=time, heater_power=power, recorded_temperature=temperature,
                  bath_temperature=BATH, field=0.0)
    wire = WireConductance([0.5, 2.0], [k * 0.5, k * 2.0])  # a straight line through zero
    for points in (1, 5):  # a straight ramp is not changed by the moving average
        result, = heat_capacity([pulse], wire=wire, addenda=None,
                                options=dataclasses.replace(NO_CUTS, smoothing_points=points))
        heating = result.heating
        np.testing.assert_allclose(heating.heat_capacity[kept(heating)],
                                   (c0 + c1 * temperature)[kept(heating)], rtol=1e-9)
        np.testing.assert_allclose(heating.rate[2:-2], rate)
        assert len(result.cooling) == 0  # this pulse has no points with the heater off


# --- addenda, sample, thermometer ------------------------------------------------

def test_addenda_is_subtracted():
    addenda = Addenda([BATH], [0.5e-6])  # the same at every temperature
    result, = heat_capacity([relaxation()], wire=WIRE, addenda=addenda, options=NO_CUTS)
    for curve in (result.heating, result.cooling):
        np.testing.assert_allclose(curve.heat_capacity[kept(curve)], C - 0.5e-6, rtol=1e-6)


def test_with_a_sample_the_result_is_per_mole():
    # 2 mg at 100 g/mol are 2e-5 mol, so 2e-6 J/K become 0.1 J/(K mol).
    sample = Sample(mass_mg=2.0, molar_mass=100.0)
    plain, = heat_capacity([relaxation()], wire=WIRE, addenda=None, options=NO_CUTS)
    molar, = heat_capacity([relaxation()], wire=WIRE, addenda=None, options=NO_CUTS,
                           sample=sample)
    for curve in (molar.heating, molar.cooling):
        np.testing.assert_allclose(curve.heat_capacity[kept(curve)], 0.1, rtol=1e-6)
    np.testing.assert_allclose(molar.heating.uncertainty, plain.heating.uncertainty * 5e4)


def test_thermometer_converts_resistance():
    # The thermometer of test_thermometer.py: T = 5 - R/100.
    thermometer = Thermometer({0.0: ([1.0, 2.0, 3.0, 4.0], [400.0, 300.0, 200.0, 100.0])})
    pulse = relaxation()
    resistance = 100.0 * (5.0 - pulse.recorded_temperature)
    measured = Pulse(time=pulse.time, heater_power=pulse.heater_power,
                     thermometer_resistance=resistance, bath_temperature=BATH, field=0.0)
    result, = heat_capacity([measured], wire=WIRE, addenda=None, thermometer=thermometer,
                            options=NO_CUTS)
    np.testing.assert_allclose(result.heating.temperature, pulse.recorded_temperature[:POINTS])
    for curve in (result.heating, result.cooling):
        np.testing.assert_allclose(curve.heat_capacity[kept(curve)], C, rtol=1e-6)


def test_resistance_without_a_thermometer_is_reported():
    pulse = Pulse(time=[0.0, 1.0], heater_power=[1e-9, 0.0],
                  thermometer_resistance=[300.0, 300.0], bath_temperature=BATH, field=0.0)
    with pytest.raises(ValueError, match="give the thermometer"):
        heat_capacity([pulse], wire=WIRE, addenda=None)


# --- which points are discarded ----------------------------------------------------
#
# Heating from 1 K to 2 K in steps of 0.05 K (21 points), then cooling back
# to 1 K (20 points). The bath is at 1 K and the highest temperature is 2 K.

def ramp_up_and_down():
    heating = np.linspace(1.0, 2.0, 21)
    cooling = np.linspace(1.95, 1.0, 20)
    return Pulse(time=np.arange(41.0), recorded_temperature=np.concatenate([heating, cooling]),
                 heater_power=np.concatenate([np.full(21, 1e-6), np.zeros(20)]),
                 bath_temperature=1.0, field=0.0)


def cut(**changes):
    options = dataclasses.replace(NO_CUTS, **changes)
    result, = heat_capacity([ramp_up_and_down()], wire=WIRE, addenda=None, options=options)
    return kept(result.heating), kept(result.cooling)


def test_ends_of_the_curves_are_always_discarded():
    heating, cooling = cut()
    assert heating == list(range(5, 18))    # without the first 5 and the last 3 of 21
    assert cooling == list(range(2, 17))    # without the first 2 and the last 3 of 20
    heating, cooling = cut(discard_first_heating=2, discard_first_cooling=4, discard_last=2)
    assert heating == list(range(2, 19))
    assert cooling == list(range(4, 18))


def test_points_close_to_the_bath_are_discarded():
    # Less than 0.325 K above the bath: up to 1.30 K, which is heating point 6.
    heating, cooling = cut(min_rise=0.325)
    assert heating == list(range(7, 18))
    # Cooling passes 1.35 K at point 12 and 1.30 K at point 13.
    assert cooling == list(range(2, 13))
    # The same limit written as a fraction of the bath temperature of 1 K.
    assert cut(min_relative_rise=0.325) == (heating, cooling)


def test_points_close_to_the_highest_temperature_are_discarded():
    # Closer to 2 K than 22 % of the rise of 1 K: above 1.78 K.
    heating, cooling = cut(top_cut_heating=0.22)
    assert heating == list(range(5, 16))    # 1.80 K is heating point 16
    assert cooling == list(range(2, 17))    # the cooling curve has its own setting
    heating, cooling = cut(top_cut_cooling=0.22)
    assert heating == list(range(5, 18))
    assert cooling == list(range(4, 17))    # 1.80 K is cooling point 3


def test_curves_too_short_for_a_derivative_give_no_values():
    pulse = Pulse(time=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                  recorded_temperature=[1.0, 1.1, 1.2, 1.3, 1.2, 1.1, 1.0],
                  heater_power=[1e-6, 1e-6, 1e-6, 1e-6, 0.0, 0.0, 0.0],
                  bath_temperature=1.0, field=0.0)
    result, = heat_capacity([pulse], wire=WIRE, addenda=None)
    assert len(result.heating) == 4 and len(result.cooling) == 3
    assert np.isnan(result.heating.heat_capacity).all()
    assert np.isnan(result.cooling.heat_capacity).all()
    assert result.heating.temperature[0] == 1.0  # the temperature is still there


# --- uncertainty: one source of error at a time -----------------------------------
#
# On the ramp above the temperature changes by 0.05 K per second, and the
# wires conduct K = 1e-7 W/K everywhere.

RATE = 0.05
NO_ERRORS = dataclasses.replace(NO_CUTS, bath_temperature_error=0.0, sample_temperature_error=0.0,
                                heater_power_error=0.0, static_offset_relative_error=0.0)


def uncertainty(wire_error=0.0, **changes):
    options = dataclasses.replace(NO_ERRORS, **changes)
    result, = heat_capacity([ramp_up_and_down()], wire=WIRE, addenda=None, options=options,
                            wire_error=wire_error)
    return result.heating, result.cooling


def test_without_errors_the_uncertainty_is_zero():
    heating, cooling = uncertainty()
    assert np.all(heating.uncertainty[kept(heating)] == 0)
    assert np.all(cooling.uncertainty[kept(cooling)] == 0)


def test_error_of_the_bath_temperature():
    heating, cooling = uncertainty(bath_temperature_error=1e-3)
    # The heat flow K (T - bath) is wrong by K x 1e-3 K.
    for curve in (heating, cooling):
        np.testing.assert_allclose(curve.uncertainty[kept(curve)], K * 1e-3 / RATE)


def test_error_of_the_heater_power():
    heating, cooling = uncertainty(heater_power_error=1e-9)
    np.testing.assert_allclose(heating.uncertainty[kept(heating)], 1e-9 / RATE)
    assert np.all(cooling.uncertainty[kept(cooling)] == 0)  # the heater is off


def test_error_of_the_wire_conductance():
    heating, _ = uncertainty(wire_error=1e-9)
    rise = heating.temperature[kept(heating)] - 1.0
    np.testing.assert_allclose(heating.uncertainty[kept(heating)], rise * 1e-9 / RATE)
    # It can also be a function of temperature.
    heating, _ = uncertainty(wire_error=lambda temperature: 1e-9 * temperature)
    temperature = heating.temperature[kept(heating)]
    np.testing.assert_allclose(heating.uncertainty[kept(heating)],
                               (temperature - 1.0) * 1e-9 * temperature / RATE)


def test_error_of_the_static_offset():
    # An offset of 0.2 known to 50 %: the flow 0.2 K (T - bath) is wrong by half of itself.
    heating, _ = uncertainty(static_offset=0.2, static_offset_relative_error=0.5)
    rise = heating.temperature[kept(heating)] - 1.0
    np.testing.assert_allclose(heating.uncertainty[kept(heating)], 0.1 * K * rise / RATE)


def test_error_of_the_sample_temperature():
    heating, _ = uncertainty(sample_temperature_error=1e-4)
    value = heating.heat_capacity[kept(heating)]
    # It changes the heat flow by K x error, and the five-point derivative by
    # sqrt(65/72) x error / time step. The time step is 1 s.
    expected = np.sqrt(K ** 2 + 65 / 72 * value ** 2) * 1e-4 / RATE
    np.testing.assert_allclose(heating.uncertainty[kept(heating)], expected)


def test_uncertainty_is_positive_also_while_cooling():
    _, cooling = uncertainty(bath_temperature_error=1e-3)
    assert np.all(cooling.rate[kept(cooling)] < 0)
    assert np.all(cooling.uncertainty[kept(cooling)] > 0)


# --- the result --------------------------------------------------------------------

def test_one_result_per_pulse_in_the_same_order():
    first, second = relaxation(), ramp_up_and_down()
    results = heat_capacity([first, second], wire=WIRE, addenda=None, options=NO_CUTS)
    assert [result.pulse for result in results] == [first, second]
    assert (len(results[0].heating), len(results[0].cooling)) == (POINTS, POINTS)
    assert (len(results[1].heating), len(results[1].cooling)) == (21, 20)
    assert heat_capacity([], wire=WIRE, addenda=None) == []


def test_curves_are_read_only():
    result, = heat_capacity([relaxation()], wire=WIRE, addenda=None)
    with pytest.raises(ValueError):
        result.heating.heat_capacity[10] = 0.0


@pytest.mark.parametrize("changes, message", [
    ({"smoothing_points": 4}, "smoothing_points must be a positive odd number"),
    ({"smoothing_points": 0}, "smoothing_points must be a positive odd number"),
    ({"discard_last": 1}, "discard_last must be at least 2"),
    ({"discard_first_heating": 0}, "discard_first_heating must be at least 2"),
])
def test_impossible_options_are_reported(changes, message):
    with pytest.raises(ValueError, match=message):
        HCOptions(**changes)


# --- moving average ----------------------------------------------------------------

def test_moving_average():
    values = [0.0, 0.0, 3.0, 0.0, 0.0, 0.0]
    assert moving_average(values, 3).tolist() == [0.0, 1.0, 1.0, 1.0, 0.0, 0.0]
    assert moving_average(values, 1).tolist() == values


def test_moving_average_uses_a_smaller_window_at_the_ends():
    averaged = moving_average([10.0, 0.0, 2.0, 0.0, 0.0, 0.0, 5.0, 0.0, 20.0], 5)
    # first and last: the value itself; second and second to last: 3 points
    assert averaged[[0, 1, -2, -1]].tolist() == [10.0, 4.0, 25.0 / 3, 20.0]
    assert averaged[2:-2] == pytest.approx([2.4, 0.4, 1.4, 1.0, 5.0])


def test_moving_average_of_a_straight_line_is_the_line():
    line = np.linspace(1.0, 2.0, 11)
    np.testing.assert_allclose(moving_average(line, 5), line)


def test_moving_average_of_fewer_values_than_the_window():
    assert moving_average([1.0, 4.0, 1.0], 5).tolist() == [1.0, 2.0, 1.0]
    assert moving_average([7.0], 5).tolist() == [7.0]
    assert moving_average([], 5).tolist() == []


# --- data that was not taken on a PPMS -----------------------------------------------

def test_plain_file_gives_the_same_as_the_ppms_file_at_its_recorded_temperature():
    folder = reference.ROOT / "data" / "NonPPMS"
    wire = WireConductance(*np.genfromtxt(folder / "wireConductivity.dat", delimiter=",",
                                          unpack=True))
    plain = heat_capacity(read_plain(folder / "YbTi2O7_nonppms_longpulse.dat"),
                          wire=wire, addenda=None)
    # The plain file holds the temperature column of the PPMS file.
    recorded = [dataclasses.replace(pulse, thermometer_resistance=None)
                for pulse in read_ppms_raw(reference.RAW_FILE)]
    ppms = heat_capacity(recorded, wire=wire, addenda=None)
    assert len(plain) == len(ppms) > 0
    for a, b in zip(plain, ppms):
        np.testing.assert_array_equal(a.heating.heat_capacity, b.heating.heat_capacity)
        np.testing.assert_array_equal(a.cooling.heat_capacity, b.cooling.heat_capacity)
    assert sum(len(kept(result.cooling)) for result in plain) > 0
