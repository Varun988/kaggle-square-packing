import numpy as np
import pytest
from src.compaction import compact,valid
from src.packing import grid_packing
from src.scoring import container_length


def test_compaction_preserves_validity_and_score():
    a=grid_packing(6)
    b,stats=compact(a,steps=30,seed=42)
    assert valid(b)
    assert container_length(b)<=container_length(a)+1e-12
    assert stats['steps']==30


def test_reject_overlaps():
    assert not valid(np.array([[0.,0.,0.],[.5,0.,0.]]))
    with pytest.raises(ValueError):
        compact(np.array([[0.,0.,0.],[.5,0.,0.]]),steps=1)
