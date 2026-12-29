import math
from experiments.structure_audit import orientation_distance


def test_square_symmetry():
    assert abs(orientation_distance(0)) < 1e-12
    assert abs(orientation_distance(math.pi / 2)) < 1e-12
    assert abs(orientation_distance(math.pi / 4) - math.pi / 4) < 1e-12
