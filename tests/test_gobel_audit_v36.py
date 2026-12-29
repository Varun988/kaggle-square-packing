import math
from experiments.gobel_audit_v36 import gobel,audit

def test_gobel_examples():
    for a,n in [(1,5),(2,10),(4,27),(5,38),(6,52),(7,67),(8,84)]:
        actual,L=gobel(a)
        assert actual==n
        assert abs(L-(a+1+math.sqrt(2)/2))<1e-12

def test_audit():
    rows=audit({5:3.0},10)
    assert rows[0]['status']=='gap'
    assert rows[0]['potential_score_gain']>0
    assert rows[1]['status']=='missing'
