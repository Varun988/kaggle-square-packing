import numpy as np
from src.packing import grid_packing
from src.portfolio import Portfolio
from src.scoring import container_length
from experiments.multi_strategy_batch import valid,consider

def test_touching_grid_not_strict():
    assert not valid(grid_packing(6))

def test_no_regression_or_write(tmp_path):
    store=Portfolio(directory=tmp_path/'best')
    a=grid_packing(6)
    assert not consider(store,6,a,'test')
    assert not (tmp_path/'best'/'n6.csv').exists()
    assert container_length(store.get(6))==3.0

def test_invalid_overlap_rejected(tmp_path):
    store=Portfolio(directory=tmp_path/'best')
    a=grid_packing(6)
    a[1,:2]=a[0,:2]
    assert not consider(store,6,a,'bad')
