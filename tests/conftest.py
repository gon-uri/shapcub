import numpy as np
import pytest


def rel_err(estimate, exact):
    """Largest absolute deviation relative to the largest exact value."""
    exact = np.asarray(exact, dtype=float)
    return float(np.abs(np.asarray(estimate) - exact).max() / np.abs(exact).max())


@pytest.fixture(scope="session")
def rel():
    return rel_err


def pytest_configure(config):
    """Figures of the whole test session are drawn with the fallback font (DejaVu Sans, shipped with
    matplotlib), so that every layout test measures the same text on every machine."""
    from shapcub import style
    style.use_font(style.FALLBACK_FONT)


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", default=False,
                     help="also run the tests marked slow (about half a minute)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        return
    skip = pytest.mark.skip(reason="slow test: run with --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
