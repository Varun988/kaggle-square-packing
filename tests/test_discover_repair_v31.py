import pytest
from experiments.discover_repair_batch import pilot


def test_invalid_n():
    with pytest.raises(ValueError):
        pilot(4,structures=1)


def test_invalid_target():
    with pytest.raises(ValueError):
        pilot(5,structures=1,shrink=1.)
