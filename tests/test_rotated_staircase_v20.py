import numpy as np
from experiments.rotated_staircase_batch import partitions, layout, rotate
from src.validator import validate_packing


def test_partitions():
    assert (3, 2, 1) in list(partitions(6, 3, 3, 100))


def test_layout():
    a = layout((3, 2, 1), 'center')
    assert a.shape == (6, 3)


def test_rotated_strict_clearance():
    a = rotate(layout((3, 2, 1), 'center'), 0.23)
    a[:, :2] *= 1.0000001
    validate_packing(a, tolerance=-1e-8)
