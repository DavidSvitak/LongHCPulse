"""Sample: amount of substance and molar quantities."""
import numpy as np
import pytest

import reference
from LongHCPulse import Sample


# --- molar mass given as a number ----------------------------------------------

def test_moles():
    # 2 mg of a substance with 100 g/mol
    assert Sample(mass_mg=2.0, molar_mass=100.0).moles == pytest.approx(2e-5)


def test_per_mole():
    sample = Sample(mass_mg=2.0, molar_mass=100.0)
    assert sample.per_mole(4e-5) == pytest.approx(2.0)
    assert sample.per_mole(np.array([2e-5, 4e-5])) == pytest.approx([1.0, 2.0])


def test_per_gram():
    assert Sample(mass_mg=2.0, molar_mass=100.0).per_gram(1.0) == pytest.approx(500.0)


# --- molar mass from the formula -------------------------------------------------

def test_formula_gives_the_molar_mass():
    # H2O: 2 x 1.008 + 15.999 = 18.015 g/mol
    sample = Sample(mass_mg=18.015, formula="H2O")
    assert sample.molar_mass == pytest.approx(18.015, abs=1e-3)
    assert sample.moles == pytest.approx(1e-3, rel=1e-4)


def test_formula_with_an_isotope_and_with_a_group():
    # D2O: 2 x 2.014 + 15.999 = 20.027 g/mol
    assert Sample(mass_mg=1.0, formula="D2O").molar_mass == pytest.approx(20.027, abs=1e-3)
    # A hydrate is the salt plus its water.
    salt = Sample(mass_mg=1.0, formula="CuSO4").molar_mass
    water = Sample(mass_mg=1.0, formula="H2O").molar_mass
    assert Sample(mass_mg=1.0, formula="CuSO4(H2O)5").molar_mass == pytest.approx(salt + 5 * water)


@pytest.mark.parametrize("formula", ["Xx2O", "h2o", "H2O)", "", "   ", 12])
def test_unreadable_formula_is_reported(formula):
    with pytest.raises(ValueError, match="chemical formula"):
        Sample(mass_mg=1.0, formula=formula)


# --- both, or neither -----------------------------------------------------------

def test_given_molar_mass_is_kept_if_it_agrees_with_the_formula():
    sample = Sample(mass_mg=1.0, molar_mass=18.02, formula="H2O")  # rounded
    assert sample.molar_mass == 18.02


def test_molar_mass_that_contradicts_the_formula_is_reported():
    # 20.0 g/mol is heavy water, not H2O
    with pytest.raises(ValueError, match="does not match the formula 'H2O'"):
        Sample(mass_mg=1.0, molar_mass=20.0, formula="H2O")


def test_one_hydrogen_too_many_is_noticed_in_a_heavy_compound():
    heavy = Sample(mass_mg=1.0, formula="Yb2Ti2O7").molar_mass
    with pytest.raises(ValueError, match="does not match the formula"):
        Sample(mass_mg=1.0, molar_mass=heavy, formula="Yb2Ti2O7H")


def test_without_molar_mass_the_amount_in_moles_is_unknown():
    sample = Sample(mass_mg=2.0)
    assert sample.molar_mass is None
    with pytest.raises(ValueError, match="molar mass of the sample is not known"):
        sample.moles
    with pytest.raises(ValueError, match="molar mass of the sample is not known"):
        sample.per_mole(1.0)
    assert sample.per_gram(1.0) == pytest.approx(500.0)


def test_molar_mass_of_the_example_agrees_with_its_formula():
    # The example notebooks type in the molar mass of Yb2Ti2O7 by hand.
    Sample(mass_mg=reference.SAMPLE_MASS, molar_mass=reference.MOLAR_MASS, formula="Yb2Ti2O7")


# --- impossible values -----------------------------------------------------------

@pytest.mark.parametrize("arguments, message", [
    ({"mass_mg": 0.0}, "mass_mg must be positive"),
    ({"mass_mg": -1.0}, "mass_mg must be positive"),
    ({"mass_mg": float("nan")}, "mass_mg must be positive"),
    ({"mass_mg": 1.0, "molar_mass": 0.0}, "molar_mass must be positive"),
    ({"mass_mg": 1.0, "molar_mass": -18.0, "formula": "H2O"}, "molar_mass must be positive"),
])
def test_impossible_values_are_reported(arguments, message):
    with pytest.raises(ValueError, match=message):
        Sample(**arguments)
