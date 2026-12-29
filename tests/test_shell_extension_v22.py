import numpy as np
from experiments.shell_extension_batch import shell
from src.validator import validate_packing


def test_shell_rejects_overlapping_corner_strips():
    # The V22 proposed shell is known to overlap at the last top/right pair.
    # This is a negative regression test, not a successful construction.
    import pytest
    from src.portfolio import Portfolio

    base = Portfolio().get(5)
    validate_packing(base, tolerance=-1e-8)
    for corner in (False, True):
        with pytest.raises(ValueError, match=r"Overlapping squares: 9, 10"):
            shell(base, 2, corner)


def test_invalid_seed_shape():
    import pytest
    with pytest.raises(ValueError):
        shell(np.zeros((4, 3)), 2)
