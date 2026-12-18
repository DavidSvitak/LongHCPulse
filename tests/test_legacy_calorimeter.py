"""WireConductance, Addenda and Sample against the LongHCPulse class.

The class does not use these three objects yet: it still works on its own
arrays ``Kw``, ``AddendaHC``, ``sampmass`` and ``molarmass``. These tests
check on the example data that the objects give what the class computes.
"""
import numpy as np
import pytest

import reference
from LongHCPulse import Addenda, Sample, WireConductance
from LongHCPulse.io import read_ppms_cal, read_ppms_raw


@pytest.fixture(scope="module")
def wire():
    return WireConductance.from_calibration(read_ppms_cal(reference.CAL_FILE))


@pytest.fixture(scope="module")
def grid(wire):
    """Temperatures from below the wire conductance table to above it."""
    return np.linspace(0.5 * wire.temperature[0], 1.2 * wire.temperature[-1], 400)


def test_wire_conductance(loaded, wire, grid):
    np.testing.assert_array_equal(wire(grid), loaded._WireCond(grid))


def test_wire_conductance_integral(loaded, wire, grid):
    for lower in grid[::40]:
        upper = grid[grid > lower]
        by_the_class = [loaded._WireCondIntegral(lower, temperature) for temperature in upper]
        # The two add up the same trapezoids in a different order, so they
        # agree to rounding and not bit for bit.
        assert wire.integral(lower, upper) == pytest.approx(by_the_class, rel=1e-10)


def test_addenda(computed, grid):
    addenda = Addenda.from_pulses(read_ppms_raw(reference.RAW_FILE))
    # heatcapacity() has sorted the table of the class by temperature.
    np.testing.assert_array_equal(addenda.temperature, computed.AddendaHC[0])
    np.testing.assert_array_equal(addenda.heat_capacity, computed.AddendaHC[1])
    np.testing.assert_array_equal(addenda(grid), computed._addenda(grid))


def test_sample(loaded):
    sample = Sample(mass_mg=loaded.sampmass, molar_mass=loaded.molarmass)
    # The factor by which heatcapacity() converts J/K to J/(K mol).
    assert sample.per_mole(1.0) == loaded.molarmass / (loaded.sampmass * 1e-3)
