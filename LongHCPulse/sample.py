"""The measured sample."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import periodictable

# A molar mass given together with a formula has to agree with the formula to
# within this fraction. A rounded value passes; a formula with one atom too
# many or too few does not.
_FORMULA_TOLERANCE = 1e-3


def _molar_mass_of(formula: str) -> float:
    """Molar mass in g/mol of a chemical formula, for natural isotope abundances."""
    if not isinstance(formula, str) or not formula.strip():
        raise ValueError(f"{formula!r} is not a chemical formula")
    try:
        return float(periodictable.formula(formula).mass)
    except Exception as error:  # periodictable passes on the errors of its parser
        raise ValueError(f"cannot read the chemical formula {formula!r}: {error}") from error


@dataclass(frozen=True)
class Sample:
    """Amount of sample, used to convert measured quantities to molar ones.

    Give the molar mass, or give the chemical formula and the molar mass is
    computed from it. The formula is read by the periodictable package, which
    also understands isotopes and groups: ``"D2O"``, ``"Fe[56]2O3"``,
    ``"CuSO4(H2O)5"``.

    If both are given, the molar mass is used as given, but it has to agree
    with the formula to within 0.1 %. If neither is given, the amount in
    moles is unknown: :meth:`per_gram` works, :attr:`moles` and
    :meth:`per_mole` raise an error.
    """

    mass_mg: float  # mg
    molar_mass: Optional[float] = None  # g/mol
    formula: Optional[str] = None  # for example "Yb2Ti2O7"

    def __post_init__(self):
        if not self.mass_mg > 0:
            raise ValueError(f"mass_mg must be positive, not {self.mass_mg!r}")
        if self.molar_mass is not None and not self.molar_mass > 0:
            raise ValueError(f"molar_mass must be positive, not {self.molar_mass!r}")
        if self.formula is not None:
            from_formula = _molar_mass_of(self.formula)
            if self.molar_mass is None:
                object.__setattr__(self, "molar_mass", from_formula)
            elif abs(self.molar_mass - from_formula) > _FORMULA_TOLERANCE * from_formula:
                raise ValueError(
                    f"molar_mass {self.molar_mass:g} g/mol does not match the formula "
                    f"{self.formula!r}, which gives {from_formula:g} g/mol")

    @property
    def moles(self) -> float:
        """Amount of sample in mol."""
        return self.mass_mg * 1e-3 / self._known_molar_mass()

    def per_mole(self, quantity):
        """Convert a quantity of the whole sample to one mole of it.

        For example a heat capacity in J/K becomes J/(K mol). ``quantity`` is
        a number or an array.
        """
        return quantity * (self._known_molar_mass() / (self.mass_mg * 1e-3))

    def per_gram(self, quantity):
        """Convert a quantity of the whole sample to one gram of it."""
        return quantity / (self.mass_mg * 1e-3)

    def _known_molar_mass(self) -> float:
        if self.molar_mass is None:
            raise ValueError(
                "the molar mass of the sample is not known: give molar_mass or formula")
        return self.molar_mass
