import numpy as np
from experiments.recovery_batch import active_separation, repair
from src.validator import validate_packing


def test_axis_reach():
    axis,reach=active_separation(np.array([0.,0.,0.]),np.array([2.,0.,0.]))
    assert abs(reach-1.)<1e-10
    assert axis.shape==(2,)


def test_simple_recovery():
    a=np.array([[.5,.5,0.],[1.5,.5,0.]])
    a[1,0]=1.45
    recovered=repair(a,2.1,rounds=3)
    assert recovered is not None
    validate_packing(recovered,tolerance=-1e-8)
