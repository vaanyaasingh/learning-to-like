import pytest

from tests.fixtures import SyntheticData, make_synthetic


@pytest.fixture(scope="session")
def synthetic() -> SyntheticData:
    """Default synthetic dataset shared across tests (6 designers, 50 screens)."""
    return make_synthetic()
