import numpy as np
from experiments.multistart import strict_candidate_ok


def test_strict_clearance():
    assert strict_candidate_ok(np.array([[0., 0., 0.], [1.01, 0., 0.]]))
    assert not strict_candidate_ok(np.array([[0., 0., 0.], [1., 0., 0.]]))
    assert not strict_candidate_ok(np.array([[0., 0., 0.], [.9, 0., 0.]]))
