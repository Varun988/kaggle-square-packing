import math
import numpy as np
import pytest
from src.geometry import vertices, overlap
from src.validator import validate_packing
from src.packing import grid_packing


def test_vertices():
    v = vertices([0, 0, 0])
    assert v.shape == (4, 2)
    assert np.allclose(v[0], [-.5, -.5])


def test_touching_allowed():
    assert not overlap([0, 0, 0], [1, 0, 0])
    assert not overlap([0, 0, 0], [1, 1, 0])


def test_overlap_detected():
    assert overlap([0, 0, 0], [.9, 0, 0])
    assert overlap([0, 0, 0], [0, 0, math.pi / 4])


def test_rotated_separation():
    assert not overlap([0, 0, math.pi / 4], [2, 0, 0])


def test_validator():
    validate_packing(grid_packing(10))
    with pytest.raises(ValueError, match='Overlapping'):
        validate_packing(np.array([[0., 0., 0.], [.5, 0., 0.]]))
