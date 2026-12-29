import math
from experiments.regression_v28 import five_square_control
from src.portfolio import Portfolio
from src.scoring import container_length
from src.validator import validate_packing


def test_five_square_positive_control():
    a = five_square_control()
    validate_packing(a, tolerance=-1e-8)
    assert abs(container_length(a) - (2 + 1/math.sqrt(2))) < 1e-5


def test_known_portfolio_family():
    p = Portfolio()
    for n in (5,10,17,26):
        a = p.get(n)
        validate_packing(a, tolerance=-1e-8)
        assert abs(container_length(a) - (math.isqrt(n-1) + 1/math.sqrt(2))) < 1e-4
