import math
import numpy as np
import pytest
from src.packing import grid_packing
from src.scoring import container_length, score
from src.validator import validate_axis_aligned_grid

@pytest.mark.parametrize('n', [1, 2, 3, 4, 5, 10, 100, 1000])
def test_grid(n):
    a = grid_packing(n)
    assert a.shape == (n, 3)
    validate_axis_aligned_grid(a)
    assert container_length(a) == math.ceil(math.sqrt(n))
    assert score(n, container_length(a)) >= -1e-12

def test_rotated_extent():
    a = np.array([[0., 0., math.pi / 4]])
    assert container_length(a) == pytest.approx(math.sqrt(2))

def test_invalid_n():
    with pytest.raises(ValueError):
        grid_packing(0)
