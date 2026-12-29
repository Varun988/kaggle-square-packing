import numpy as np
from experiments.export_v7 import fast_sat

def test_sat_contact_and_overlap():
    assert fast_sat(np.array([[.5,.5,0.],[1.500001,.5,0.]]))
    assert not fast_sat(np.array([[.5,.5,0.],[1.4,.5,0.]]))

def test_bad_shape():
    assert not fast_sat(np.ones((2,2)))
