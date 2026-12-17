"""The library must keep reproducing the stored Yb2Ti2O7 results."""
import numpy as np
import pytest

import reference

# The results are bit-identical across Python 3.10-3.14 on Linux x86-64. The
# tolerance leaves room for last-bit differences on other platforms, which the
# heat capacity amplifies because it divides by dT/dt, a difference of nearly
# equal temperatures. Real regressions are many orders of magnitude larger.
RTOL = 1e-7

GOLDEN_KEYS = sorted(np.load(reference.GOLDEN_FILE).files)


@pytest.fixture(scope="module")
def golden():
    with np.load(reference.GOLDEN_FILE) as data:
        return {key: data[key] for key in data.files}


@pytest.fixture(scope="module")
def result():
    return reference.run_reference()


def test_same_quantities(result):
    assert sorted(result) == GOLDEN_KEYS


@pytest.mark.parametrize("key", GOLDEN_KEYS)
def test_matches_golden(key, result, golden):
    assert result[key].shape == golden[key].shape
    # equal_nan also requires the discarded (NaN) points to be the same ones.
    np.testing.assert_allclose(result[key], golden[key], rtol=RTOL, atol=0, equal_nan=True)
