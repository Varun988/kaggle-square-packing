import numpy as np
from experiments.block_discovery_batch import layout, penetration, candidates


def test_counts():
    a=layout(((1,1),)*4, 3., 1.5, 1.5, .78539816339)
    assert a.shape == (5,3)


def test_overlap():
    assert penetration(np.array([0.,0.,0.]),np.array([.5,0.,0.]))>0
    assert penetration(np.array([0.,0.,0.]),np.array([2.,0.,0.]))<0


def test_candidate_generation():
    shapes,total=candidates(11,10,27)
    assert total>0 and len(shapes)<=10
    assert all(sum(w*h for w,h in s)==10 for s in shapes)
