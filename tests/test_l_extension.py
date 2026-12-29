import math
import pytest
from src.l_extension import construct,counts
from src.scoring import container_length
from src.validator import validate_packing

def test_counts():
    assert counts()[:4]==[5,10,17,26]
    assert counts()[-1]==962

def test_small_valid_and_improved():
    for p in (2,3,4,5):
        a=construct(p)
        assert len(a)==p*p+1
        validate_packing(a,tolerance=-1e-8)
        assert container_length(a)<p+1
        assert abs(container_length(a)-(p+1/math.sqrt(2)))<1e-5

def test_bad_p():
    with pytest.raises(ValueError): construct(1)
    with pytest.raises(ValueError): construct(32)
