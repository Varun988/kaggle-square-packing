import math
import numpy as np
from experiments.gobel_construct_v38 import construct,D
from src.validator import validate_packing
from src.scoring import container_length

def test_counts_and_geometry():
    for a,n in [(1,5),(2,10),(4,27),(5,38),(6,52),(8,84)]:
        got,p=construct(a)
        assert got==n and p.shape==(n,3)
        validate_packing(p,tolerance=-1e-8)
        assert container_length(p)<a+1+D+1e-5

def test_reject_bad_inputs():
    import pytest
    with pytest.raises(ValueError):construct(0)
    with pytest.raises(ValueError):construct(4,clearance=-1)

def test_angle_family():
    n,p=construct(4)
    assert sum(abs(x-math.pi/4)<1e-10 for x in p[:,2])==5
