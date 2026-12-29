from src.optimizer import anneal
from src.validator import validate_packing


def test_anneal_never_degrades():
    squares, stats = anneal(n=5, steps=80, seed=1)
    validate_packing(squares, tolerance=0.0)
    assert stats['best_L'] <= stats['baseline_L'] + 1e-12
    assert stats['steps'] == 80
