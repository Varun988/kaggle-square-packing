import numpy as np
import pytest
from src.packing import grid_packing
from src.scoring import container_length
from src.constrained_refine import dimensions,overlap_penalty,refine,safe

def test_dimensions_grid():
    assert dimensions(grid_packing(6))==(3.0,2.0)

def test_overlap_penalty():
    a=grid_packing(2)
    assert overlap_penalty(a)==pytest.approx(0,abs=1e-12)
    a[1,0]=a[0,0]
    assert overlap_penalty(a)>0

def test_refine_preserves_validity_and_length():
    a=grid_packing(3)
    b,stats=refine(a,maxiter=2,restarts=1,seed=42)
    assert safe(b,0)
    assert container_length(b)<=container_length(a)+1e-12
    assert stats['attempts']==3

def test_bad_inputs():
    with pytest.raises(ValueError):
        refine(np.empty((0,3)))
