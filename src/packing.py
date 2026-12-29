import math
import numpy as np

def grid_packing(n: int) -> np.ndarray:
    """Return (n,3) x/y/angle unit squares in a nonoverlapping grid."""
    if not isinstance(n, (int, np.integer)) or not 1 <= n <= 1000:
        raise ValueError('n must be an integer in [1, 1000]')
    side = math.isqrt(n)
    if side * side < n:
        side += 1
    idx = np.arange(n)
    return np.column_stack((idx % side + 0.5, idx // side + 0.5, np.zeros(n)))
