import numpy as np
from src.portfolio import Portfolio,constructions
from src.scoring import container_length
from src.validator import validate_axis_aligned_grid


def test_constructions():
    for n in [1,2,5,10,30]:
        for a in constructions(n).values():
            assert a.shape==(n,3)
            validate_axis_aligned_grid(a)


def test_store_preserves_best(tmp_path):
    store=Portfolio(tmp_path)
    a=np.array([[0.,0.,0.],[1.1,0.,0.]])
    accepted,old,new=store.add(2,a,'test')
    assert not accepted  # Baseline n=2 has L=2, this has L=2.1
    assert container_length(store.get(2))==2.0


def test_store_rejects_overlap(tmp_path):
    store=Portfolio(tmp_path)
    try:
        store.add(2,np.array([[0.,0.,0.],[.5,0.,0.]]),'bad')
        assert False,'Should reject overlap'
    except ValueError:
        pass
