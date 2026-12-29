import math
import numpy as np

def container_length(squares: np.ndarray) -> float:
    """Exact axis-aligned bounding side length for rotated unit squares."""
    a = np.asarray(squares, dtype=float)
    if a.ndim != 2 or a.shape[1] != 3 or len(a) == 0 or not np.isfinite(a).all():
        raise ValueError('Expected finite nonempty (n,3) coordinates')
    x, y, theta = a.T
    half = (np.abs(np.cos(theta)) + np.abs(np.sin(theta))) / 2
    return float(max(np.max(x + half) - np.min(x - half),
                     np.max(y + half) - np.min(y - half)))

def score(n: int, length: float) -> float:
    return length / math.sqrt(n) - 1.0
