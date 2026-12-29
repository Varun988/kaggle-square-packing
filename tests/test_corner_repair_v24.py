import numpy as np
from experiments.corner_repair_batch import penetration, violation


def test_sat():
    assert penetration(np.array([0., 0., 0.]), np.array([2., 0., 0.])) < 0
    assert penetration(np.array([0., 0., 0.]), np.array([.5, 0., 0.])) > 0


def test_violation():
    a = np.array([[.5, .5, 0.], [1.5, .5, 0.]])
    assert violation(a, 2., [0, 1]) < 1e-10
    a[1, 0] = .7
    assert violation(a, 2., [0, 1]) > 0
