import numpy as np
from experiments.continuation_batch import penetration, collision_energy


def test_separated():
    assert penetration(np.array([0., 0., 0.]), np.array([2., 0., 0.])) < 0


def test_overlapping():
    assert penetration(np.array([0., 0., 0.]), np.array([0.5, 0., 0.])) > 0


def test_collision_energy():
    assert collision_energy(np.array([[0., 0., 0.], [2., 0., 0.]])) == 0
    assert collision_energy(np.array([[0., 0., 0.], [0.5, 0., 0.]])) > 0
