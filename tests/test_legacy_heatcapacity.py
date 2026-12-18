"""The LongHCPulse class against heat_capacity() fed directly from the files.

The class reaches heat_capacity() through its own arrays. Here the same
example is taken from the files to the result with the new objects only, and
the two have to give the same numbers.
"""
import dataclasses

import numpy as np
import pytest

import reference
from LongHCPulse import Addenda, HCOptions, Sample, WireConductance, heat_capacity
from LongHCPulse.io import read_ppms_raw


@pytest.fixture(scope="module")
def pulses():
    return read_ppms_raw(reference.RAW_FILE)


def test_addenda_table(computed, pulses):
    addenda = Addenda.from_pulses(pulses)
    # heatcapacity() has sorted the table of the class by temperature.
    np.testing.assert_array_equal(addenda.temperature, computed.AddendaHC[0])
    np.testing.assert_array_equal(addenda.heat_capacity, computed.AddendaHC[1])


def test_heat_capacity(computed, pulses):
    # The class looks up the thermometer at the field rounded to 1 Oe, and
    # takes a slightly negative zero field as zero.
    pulses = [dataclasses.replace(pulse, field=max(round(pulse.field), 0.0)) for pulse in pulses]
    spread = computed.avgThermCondWire  # wire conductance of the short pulses: T, mean, spread
    results = heat_capacity(
        pulses,
        thermometer=computed.thermometer,
        wire=WireConductance(computed.Kw[0], computed.Kw[1]),  # as rescaled in reference.compute
        addenda=Addenda.from_pulses(pulses),
        sample=Sample(mass_mg=reference.SAMPLE_MASS, molar_mass=reference.MOLAR_MASS),
        wire_error=lambda temperature: np.interp(temperature, spread[0], spread[2]),
        options=HCOptions(),
    )
    assert len(results) == len(computed.HC)
    for i, result in enumerate(results):
        for k, curve in enumerate([result.heating, result.cooling]):
            np.testing.assert_array_equal(curve.temperature, computed.T[i, :, k])
            # reference.compute ends with scale(2): per Yb ion, half of per formula unit
            np.testing.assert_allclose(curve.heat_capacity / 2, computed.HC[i, :, k],
                                       rtol=1e-10, equal_nan=True)
            # The class gives the uncertainty the sign of dT/dt.
            np.testing.assert_allclose(curve.uncertainty / 2, np.abs(computed.HC_uncertainty[i, :, k]),
                                       rtol=1e-10, equal_nan=True)
