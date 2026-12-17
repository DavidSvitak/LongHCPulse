"""Importing and processing the Yb2Ti2O7 example file."""
import numpy as np

import LongHCPulse as package

N_PULSES = 221
N_POINTS = 128
FIELDS_OE = [0, 200, 400, 600, 800, 1000, 1250, 1500, 1750, 2000, 2500, 3000,
             3500, 4000, 4500, 5000, 6000, 7000, 8000, 9000, 10000]


def test_package_exports_the_class():
    assert isinstance(package.LongHCPulse, type)


def test_all_pulses_are_read(loaded):
    # axes: pulse, (time, temperature, heater power), point, (heating, cooling)
    assert loaded.rawdata.shape == (N_PULSES, 3, N_POINTS, 2)
    assert len(loaded.Tb) == N_PULSES
    assert sorted(set(loaded.Bfield.tolist())) == FIELDS_OE


def test_short_pulses_are_recognised(loaded):
    assert np.count_nonzero(loaded.ShortPulse) == 93
    assert [float(b) for b in loaded.avgSpB] == [0.0, 3000.0]
    # The two fields hold different numbers of averaged points.
    assert [len(c) for c in loaded.avgSpHc] == [11, 20]
    assert [len(t) for t in loaded.avgSpT] == [11, 20]


def test_calibration_is_read(loaded):
    assert loaded.CalFields["f0"] == 0.0
    assert len(loaded.CalFields) == 5
    assert loaded.Kw.shape[0] == 2
    assert np.all(np.diff(loaded.Kw[0]) > 0)


def test_temperature_is_recomputed_from_resistance(loaded):
    temperature = loaded.rawdata[:, 1]
    assert np.all(np.isfinite(temperature))
    assert 0.05 < temperature.min() < temperature.max() < 1.0


def test_heatcapacity_shapes_and_cuts(computed):
    assert computed.HC.shape == (N_PULSES, N_POINTS, 2)
    assert computed.T.shape == computed.HC.shape
    assert computed.HC_uncertainty.shape == computed.HC.shape
    kept = np.isfinite(computed.HC)
    # The derivative stencil cannot be evaluated at the ends of a pulse.
    assert not kept[:, [0, 1, -3, -2, -1], :].any()
    # Every long pulse keeps part of its cooling curve.
    long_pulses = computed.ShortPulse == 0
    assert kept[long_pulses, :, 1].any(axis=1).all()
    assert np.array_equal(kept, np.isfinite(computed.HC_uncertainty))


def test_scale_divides_all_heat_capacities(computed):
    before_hc = computed.HC.copy()
    before_short = [list(values) for values in computed.avgSpHc]
    computed.scale(4)
    np.testing.assert_allclose(computed.HC, before_hc / 4, equal_nan=True)
    for scaled, original in zip(computed.avgSpHc, before_short):
        np.testing.assert_allclose(scaled, np.array(original) / 4)
