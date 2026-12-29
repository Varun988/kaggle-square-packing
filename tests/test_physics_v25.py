import numpy as np
from experiments.physics_batch import separating_push, overlap_energy, outside


def test_push_for_overlap():
    a = np.array([0., 0., 0.])
    b = np.array([.5, 0., 0.])
    assert separating_push(a, b) is not None


def test_no_push_when_separated():
    a = np.array([0., 0., 0.])
    b = np.array([2., 0., 0.])
    assert separating_push(a, b) is None


def test_energy():
    a = np.array([[.5, .5, 0.], [1.5, .5, 0.]])
    assert outside(a, 2.) < 1e-10
    assert overlap_energy(a) > 0  # strict clearance treats touching as contact
