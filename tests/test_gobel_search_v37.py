import math
from experiments.gobel_search_v37 import overlap,inside,search

def test_sat_contact():
    assert not overlap((.5,.5,0),(1.5,.5,0))
    assert overlap((.5,.5,0),(1.4,.5,0))

def test_bounds():
    assert inside((.5,.5,0),1)
    assert not inside((.4,.5,0),1)

def test_search_smoke():
    r=search(1,shifts=1,time_limit=.5)
    assert r['n']==5
    assert isinstance(r['feasible'],bool)
