import numpy as np
from experiments.cpsat_batch import overlaps, placements


def test_overlap():
    assert overlaps(np.array([0., 0., 0.]), np.array([.5, 0., 0.]))
    assert not overlaps(np.array([0., 0., 0.]), np.array([2., 0., 0.]))


def test_placements_inside_box():
    options = placements(4., .5)
    assert len(options) > 0
    for x, y, theta in options:
        h = (abs(np.cos(theta)) + abs(np.sin(theta))) / 2
        assert x-h >= 0 and y-h >= 0
        assert x+h <= 4 and y+h <= 4
