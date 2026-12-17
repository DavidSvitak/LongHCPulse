"""The plotting and export methods run on the example data."""
import numpy as np
import pytest

import reference


def test_lineplot_all_fields(computed, ax):
    computed.lineplot(ax, "All", demag=False)
    assert len(ax.lines) > 0
    assert len(computed.labels) == 21
    assert len(computed.shortpulselabels) == 2


def test_lineplot_selected_fields_and_heating_pulses(computed, ax):
    computed.lineplot(ax, [0.0, 1000.0], plotHeatPulses=True)
    assert len(ax.lines) > 0


def test_lineplot_combine(computed, ax):
    computed.lineplotCombine(ax, "All", smooth=0, demag=False)
    assert len(computed.CombT) == len(computed.CombHC) == 21
    for temperature, heat_capacity in zip(computed.CombT, computed.CombHC):
        assert len(temperature) == len(heat_capacity) > 0
        assert np.all(np.diff(temperature) >= 0)


@pytest.mark.parametrize("method", ["plotHC", "plotHCT"])
def test_single_pulse_plots(computed, ax, method):
    long_pulse = int(np.flatnonzero(computed.ShortPulse == 0)[0])
    short_pulse = int(np.flatnonzero(computed.ShortPulse)[0])
    plot = getattr(computed, method)
    plot(ax, index=long_pulse, heatingcolor="darkred", coolingcolor="darkblue",
         PlotUncertainty=True)
    plot(ax, index=short_pulse, shortpulsecolor="k")
    assert len(ax.lines) == 3


def test_entropy(computed, ax):
    computed.plotEntropy(ax, "All", smooth=3)
    assert len(computed.Entropy) == len(computed.CombT)
    for entropy, temperature in zip(computed.Entropy, computed.CombT):
        assert len(entropy) == len(temperature)
        assert np.all(np.isfinite(entropy))


@pytest.mark.filterwarnings("ignore:Mean of empty slice")
def test_meshgrid_all_fields(computed):
    intensity, field_edges = computed.meshgrid(Tarray=reference.MESH_T_EDGES, Barray="All")
    assert intensity.shape == (21, len(reference.MESH_T_EDGES) - 1)
    assert len(field_edges) == 22


def test_demagnetization_lowers_the_internal_field(computed):
    computed.scaleDemagFactor(demagFac=reference.DEMAG_FACTOR,
                              magvsfield=reference.magnetization())
    in_field = computed.Bfield > 0
    assert np.all(computed.ScaledBfield[in_field] < computed.Bfield[in_field])
    assert np.all(computed.ScaledBfield[in_field] > 0)
    assert np.all(computed.ScaledBfield[~in_field] == 0)


def test_savetraces(computed, tmp_path):
    outfile = tmp_path / "traces.txt"
    computed.savetraces(str(outfile), Barray=[0.0])
    lines = outfile.read_text().splitlines()
    assert lines[0].startswith("# Heat Capacity data from LongHCPulse")
    assert any(line.startswith("# B=0.0") for line in lines)


def test_savetrace(computed, tmp_path):
    long_pulse = int(np.flatnonzero(computed.ShortPulse == 0)[0])
    computed.savetrace(long_pulse, str(tmp_path / "pulse"))
    for suffix in ("_heating.txt", "_cooling.txt", "_raw-pulse.txt"):
        assert (tmp_path / ("pulse" + suffix)).stat().st_size > 0
