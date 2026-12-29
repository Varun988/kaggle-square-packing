import numpy as np
from experiments.mixed_orientation_batch import penetration, violations


def test_sat_separated():
    assert penetration(np.array([0., 0., 0.]), np.array([2., 0., 0.])) < 0


def test_sat_rotated_overlap():
    assert penetration(np.array([0., 0., 0.]), np.array([0.4, 0., 0.3])) > 0


def test_feasible_and_infeasible():
    a = np.array([[0.5, 0.5, 0.], [1.5, 0.5, 0.]])
    assert violations(a, 2., margin=0.) == 0
    assert violations(a, 1.8) > 0
