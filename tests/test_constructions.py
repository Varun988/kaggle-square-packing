import math
import pytest
from src.constructions import lattice,search
from src.validator import validate_packing


def test_rotated_lattice_safe():
    for angle in (0,math.pi/12,math.pi/4):
        a=lattice(7,3,3,angle,'center')
        validate_packing(a,tolerance=-1e-8)


def test_search():
    ranked=search(5,angles=3,limit=2)
    assert len(ranked)==2
    assert ranked[0][0]<=ranked[1][0]


def test_bad_capacity():
    with pytest.raises(ValueError):
        lattice(10,2,2,0)
