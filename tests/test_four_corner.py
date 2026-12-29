import math
import pytest
from src.four_corner import construct,target_counts
from src.scoring import container_length
from src.validator import validate_packing

def test_family_counts():
    assert target_counts()[:3]==[5,17,37]
    assert target_counts()[-1]==901

def test_valid_small():
    for k in (1,2,3):
        a=construct(k)
        assert len(a)==4*k*k+1
        validate_packing(a,tolerance=-1e-8)
        assert container_length(a)<2*k+1
        assert abs(container_length(a)-(2*k+1/math.sqrt(2)))<1e-5

def test_bad_inputs():
    with pytest.raises(ValueError):
        construct(0)
    with pytest.raises(ValueError):
        construct(16)
