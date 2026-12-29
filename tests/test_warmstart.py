import numpy as np
import pytest
from src.packing import grid_packing
from src.scoring import container_length
from src.warmstart import search, safe

def test_safe_nonregression():
    a=grid_packing(6)
    b,stats=search(a,steps=30,seed=42)
    assert safe(b,0)
    assert container_length(b)<=container_length(a)+1e-12
    assert stats['steps']==30

def test_reproducible():
    a=grid_packing(5)
    b,_=search(a,steps=20,seed=7)
    c,_=search(a,steps=20,seed=7)
    assert np.array_equal(b,c)

def test_invalid_inputs():
    with pytest.raises(ValueError):
        search(np.zeros((0,3)))
    with pytest.raises(ValueError):
        search(grid_packing(3),steps=0)
