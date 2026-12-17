import copy

import matplotlib

matplotlib.use("Agg")  # CI has no display; must be set before pyplot is imported

import matplotlib.pyplot as plt
import pytest

import reference


@pytest.fixture(scope="session")
def _loaded():
    return reference.load_example()


@pytest.fixture(scope="session")
def _computed(_loaded):
    return reference.compute(copy.deepcopy(_loaded))


@pytest.fixture
def loaded(_loaded):
    """The example data as imported, before heatcapacity() is called."""
    return copy.deepcopy(_loaded)


@pytest.fixture
def computed(_computed):
    """The example data with heat capacity computed, per Yb ion."""
    return copy.deepcopy(_computed)


@pytest.fixture
def ax():
    fig, axes = plt.subplots()
    yield axes
    plt.close(fig)
