import numpy as np
from .geometry import overlap


def validate_packing(squares, tolerance=1e-10):
    """Check every pair for overlap; O(n^2), reliable for n <= 1000.

    Returns None for a valid arrangement; raises ValueError otherwise.
    """
    a = np.asarray(squares, dtype=float)
    if a.ndim != 2 or a.shape[1] != 3 or len(a) == 0 or not np.isfinite(a).all():
        raise ValueError('Expected finite nonempty (n, 3) array')
    n = len(a)
    extents = (np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2]))) / 2
    for i in range(n):
        for j in range(i + 1, n):
            # Axis-aligned bounding box broad-phase rejection.
            limit = extents[i] + extents[j] - tolerance
            if abs(a[i, 0] - a[j, 0]) >= limit or abs(a[i, 1] - a[j, 1]) >= limit:
                continue
            if overlap(a[i], a[j], tolerance):
                raise ValueError(f'Overlapping squares: {i}, {j}')


def validate_axis_aligned_grid(squares, tol=1e-10):
    """Fast validation of baseline placements on the integer unit grid."""
    a = np.asarray(squares, dtype=float)
    if a.ndim != 2 or a.shape[1] != 3 or len(a) == 0 or not np.isfinite(a).all():
        raise ValueError('Invalid square array')
    if not np.all(np.abs(a[:, 2]) <= tol):
        raise ValueError('Expected unrotated squares')
    if not np.allclose(a[:, :2] - 0.5, np.rint(a[:, :2] - 0.5), atol=tol, rtol=0):
        raise ValueError('Squares must be on the unit grid')
    if len(np.unique(np.rint(a[:, :2] - 0.5).astype(int), axis=0)) != len(a):
        raise ValueError('Overlapping grid cells')
