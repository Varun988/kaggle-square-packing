from experiments.gobel_integrate_v39 import integrate

def test_dry_run_no_mutation():
    rows=integrate([4],save=False)
    assert rows[0]['n']==27
    assert rows[0]['candidate_L']<5.708
    assert not rows[0]['portfolio_updated']
