"""Reference analysis of the Yb2Ti2O7 example, shared by the tests.

``run_reference()`` repeats the steps of the example notebooks and returns
every numerical result as a flat dict of arrays. ``tests/golden/yb2ti2o7.npz``
holds the output of that function, and ``test_golden.py`` checks that the
library still reproduces it.

Regenerate the golden file only when a numerical change is intended:

    uv run python tests/reference.py

and commit the new file together with the change that caused it.
"""
import warnings
from pathlib import Path

import numpy as np

from LongHCPulse import LongHCPulse

ROOT = Path(__file__).resolve().parent.parent
RAW_FILE = ROOT / "data" / "PPMS" / "Yb2Ti2O7_longpulse.raw"
CAL_FILE = ROOT / "data" / "PPMS" / "DRPuck27.cal"
MAGNETIZATION_FILE = ROOT / "data" / "PPMS" / "YbTiO_MvsB_100mK.txt"
GOLDEN_FILE = Path(__file__).resolve().parent / "golden" / "yb2ti2o7.npz"

MOLAR_MASS = 2 * 173.201 + 2 * 47.867 + 7 * 15.9994  # g/mol, Yb2Ti2O7
SAMPLE_MASS = 1.04  # mg
DEMAG_FACTOR = 0.68
MESH_T_EDGES = np.arange(0.0, 0.9, 0.004)


def load_example():
    """Import the raw file exactly as the example notebooks do."""
    return LongHCPulse(
        datafile=str(RAW_FILE),
        calfile=str(CAL_FILE),
        sampmass=SAMPLE_MASS,
        molarmass=MOLAR_MASS,
        scaleshortpulse=1e-6 / (SAMPLE_MASS * 1e-3) * MOLAR_MASS,
    )


def compute(hc):
    """Rescale the wire conductivity, compute C and convert to per Yb ion."""
    hc.Kw[1] = hc.Kw[1] * 0.65 + 2.5e6 * hc.Kw[1] ** 2
    hc.heatcapacity()
    hc.scale(2)
    return hc


def magnetization():
    """M (A/m) against internal field (Oe), as built in YbTiO_HeatCapacity.ipynb."""
    mu_B = 9.27401e-24
    mu0 = 4 * np.pi * 1e-7
    fu_volume = 10.01247e-10 ** 3 / 8  # m^3 per formula unit
    m_vs_b = np.genfromtxt(MAGNETIZATION_FILE, skip_header=1, unpack=True)
    m_vs_b[1] = m_vs_b[1] * mu_B / fu_volume
    m_vs_b[0] = m_vs_b[0] - mu0 * 1 / 3 * m_vs_b[1]  # measured on a sphere
    m_vs_b[0] = m_vs_b[0] * 10000
    return m_vs_b


def _add_ragged(out, name, sequences):
    """Store a list of unequal-length sequences as one flat array plus lengths."""
    arrays = [np.asarray(s, dtype=float) for s in sequences]
    out[name] = np.concatenate(arrays) if arrays else np.empty(0)
    out[name + "__lengths"] = np.array([len(a) for a in arrays])


def run_reference():
    """Run the full example analysis and return all numerical results."""
    import matplotlib.pyplot as plt

    hc = compute(load_example())
    out = {
        "T": hc.T,
        "HC": hc.HC,
        "HC_uncertainty": hc.HC_uncertainty,
        "Bfield": hc.Bfield,
        "Tb": hc.Tb,
        "Tsamp": hc.Tsamp,
        "ShortPulse": hc.ShortPulse,
        "avgSpB": np.asarray(hc.avgSpB, dtype=float),
        "avgThermCondWire": hc.avgThermCondWire,
    }
    _add_ragged(out, "avgSpT", hc.avgSpT)
    _add_ragged(out, "avgSpHc", hc.avgSpHc)

    fig, ax = plt.subplots()
    try:
        hc.lineplotCombine(ax, "All", smooth=0, demag=False)
        out["CombB"] = np.asarray(hc.CombB, dtype=float)
        _add_ragged(out, "CombT", hc.CombT)
        _add_ragged(out, "CombHC", hc.CombHC)

        # The traces are already combined, so plotEntropy integrates the
        # smooth=0 curves from above and its own smooth argument is not used.
        hc.plotEntropy(ax, "All", smooth=3)
        _add_ragged(out, "Entropy", hc.Entropy)
    finally:
        plt.close(fig)

    with warnings.catch_warnings():
        # Temperature bins with no data are averaged to NaN on purpose.
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        intensity, field_edges = hc.meshgrid(Tarray=MESH_T_EDGES, Barray="All")
    out["mesh"] = np.ma.filled(intensity.astype(float), np.nan)
    out["mesh_field_edges"] = np.asarray(field_edges, dtype=float)

    hc.scaleDemagFactor(demagFac=DEMAG_FACTOR, magvsfield=magnetization())
    out["ScaledBfield"] = hc.ScaledBfield
    out["ScaledavgSpB"] = hc.ScaledavgSpB
    out["ScaledCombB"] = hc.ScaledCombB
    return {name: np.asarray(value) for name, value in out.items()}


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    GOLDEN_FILE.parent.mkdir(exist_ok=True)
    np.savez_compressed(GOLDEN_FILE, **run_reference())
    print(f"wrote {GOLDEN_FILE} ({GOLDEN_FILE.stat().st_size / 1e6:.2f} MB)")
