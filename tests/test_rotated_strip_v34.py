import numpy as np
from experiments.rotated_strip_batch import layout,energy


def test_counts():
    for k in (3,4,5):
        a=layout(k,[k,.5,.8,.5,.2])
        assert a.shape==(k*k+2,3)


def test_energy_positive_for_bad_layout():
    a=layout(3,[3,.1,.1,.5,0.])
    assert energy(a,3.95)>0
