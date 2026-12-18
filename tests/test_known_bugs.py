"""Known defects, written as the behaviour we want.

Every test here is expected to fail today. ``strict=True`` makes the suite
fail as soon as one starts passing, so the fix and the removal of the marker
land in the same change.
"""
import numpy as np
import pytest

import reference
from LongHCPulse import LongHCPulse, Thermometer
from LongHCPulse.io import read_ppms_cal
from test_legacy_import import write_raw


@pytest.mark.xfail(strict=True, raises=TypeError,
                   reason="saveData opens the pickle file in text mode")
def test_save_and_reload(computed, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    computed.saveData("processed.pickle")
    reloaded = LongHCPulse("processed.pickle")
    np.testing.assert_array_equal(reloaded.HC, computed.HC)


@pytest.mark.xfail(strict=True, raises=ValueError,
                   reason="field selection is compared to 'All' with ==, which fails for arrays")
@pytest.mark.parametrize("method", ["lineplot", "lineplotCombine"])
def test_fields_given_as_numpy_array(computed, ax, method):
    fields = np.array([0.0, 1000.0])
    if method == "lineplot":
        computed.lineplot(ax, fields)
    else:
        computed.lineplotCombine(ax, fields, smooth=0, demag=False)
    assert len(ax.lines) > 0


@pytest.mark.xfail(strict=True, raises=NameError,
                   reason="meshgrid only defines the scaled fields when Barray='All'")
@pytest.mark.filterwarnings("ignore:Mean of empty slice")
def test_meshgrid_with_selected_fields(computed):
    intensity, field_edges = computed.meshgrid(Tarray=reference.MESH_T_EDGES,
                                               Barray=[0.0, 1000.0])
    assert intensity.shape == (2, len(reference.MESH_T_EDGES) - 1)


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="T_lim_heating is applied to the cooling curve and vice versa")
def test_heating_limit_trims_the_heating_curve(loaded):
    def points_kept(**limits):
        loaded.heatcapacity(T_limit=None, **limits)
        kept = np.isfinite(loaded.HC)
        return int(kept[:, :, 0].sum()), int(kept[:, :, 1].sum())

    heating, cooling = points_kept(T_lim_heating=None, T_lim_cooling=None)
    heating_cut, cooling_cut = points_kept(T_lim_heating=0.5, T_lim_cooling=None)
    assert heating_cut < heating
    assert cooling_cut == cooling


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="the short-pulse loop of scaleDemagFactor zeroes ScaledBfield "
                          "instead of ScaledavgSpB")
def test_demag_keeps_long_pulse_fields(computed):
    # Put the zero-field short-pulse entry at the list position of a pulse
    # that was measured in a field, as happens when in-field data comes first.
    in_field_pulse = int(np.flatnonzero(computed.Bfield)[0])
    computed.avgSpB = [1000.0] * in_field_pulse + [0.0]
    computed.scaleDemagFactor(demagFac=reference.DEMAG_FACTOR,
                              magvsfield=reference.magnetization())
    assert computed.ScaledBfield[in_field_pulse] > 0


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="the loop that averaged repeated calibration points never stored "
                          "its last group, and the class still leaves that group out")
def test_highest_calibration_temperature_is_used(loaded):
    thermometer = Thermometer.from_calibration(read_ppms_cal(reference.CAL_FILE))
    for name, field in loaded.CalFields.items():
        np.testing.assert_array_equal(loaded.AvgThRes[name], thermometer.tables[field])


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="a negative field is looked up as zero field")
def test_temperature_does_not_depend_on_the_sign_of_the_field(loaded):
    field = loaded.CalFields["f1"]
    resistance = loaded.AvgThRes["f1"][1]
    np.testing.assert_array_equal(loaded._resisToTemp(resistance, -field),
                                  loaded._resisToTemp(resistance, field))


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="the uncertainty is divided by dT/dt instead of by its size, "
                          "so it is negative on every cooling curve")
def test_uncertainty_is_not_negative(computed):
    uncertainty = computed.HC_uncertainty[np.isfinite(computed.HC_uncertainty)]
    assert np.all(uncertainty >= 0)


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="the moving average runs over the nan padding, which removes the "
                          "last two temperatures of every curve shorter than the longest one")
def test_shorter_curves_keep_all_their_temperatures(tmp_path):
    path = tmp_path / "pulses.raw"
    write_raw(path, [(8, 8), (6, 6)])
    hc = LongHCPulse(datafile=str(path), calfile=str(reference.CAL_FILE), sampmass=1.0)
    recorded = ~np.isnan(hc.rawdata[:, 1])
    smoothed = ~np.isnan(hc.smoothedData[:, 1])
    np.testing.assert_array_equal(smoothed, recorded)
