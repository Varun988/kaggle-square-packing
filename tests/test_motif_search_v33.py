import numpy as np
from experiments.motif_search_batch import build,penetration,motif_from_portfolio
from src.validator import validate_packing


def test_motif_valid():
    validate_packing(motif_from_portfolio(),tolerance=-1e-8)


def test_group_count():
    motif=motif_from_portfolio()
    groups=np.array([[2.,2.,0.],[6.,2.,0.],[9.,9.,0.]])
    a=build(motif,11,groups)
    assert a.shape==(11,3)


def test_separation():
    assert penetration(np.array([0.,0.,0.]),np.array([2.,0.,0.]))<0
