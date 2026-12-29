import pytest
from experiments.insertion_batch import insert_trials


def test_unsupported_size():
    with pytest.raises(ValueError):
        insert_trials(12,trials=1)


def test_impossible_target():
    with pytest.raises(ValueError):
        insert_trials(11,trials=1,shrink=1.)
