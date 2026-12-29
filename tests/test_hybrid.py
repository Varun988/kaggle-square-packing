from src.hybrid import hybrid, refine
from src.packing import grid_packing
from src.scoring import container_length
from src.validator import validate_packing


def test_refine_never_returns_invalid_or_worse():
    a = grid_packing(5)
    b = refine(a, maxiter=2)
    validate_packing(b, tolerance=0.0)
    assert container_length(b) <= container_length(a) + 1e-10


def test_hybrid_small():
    a, seed, log = hybrid(5, seeds=[42], steps=20, maxiter=2)
    validate_packing(a, tolerance=0.0)
    assert len(log) == 2
    assert container_length(a) <= 3.0
