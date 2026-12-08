import pytest

from trustcard.study import run_study


@pytest.fixture(scope="session")
def study():
    return run_study(n_boot=100, oof_repeats=2, recal_repeats=40)
