import numpy as np


def vertices(square):
    """Four counterclockwise vertices of a unit square (x, y, radians)."""
    x, y, angle = map(float, square)
    c, s = np.cos(angle), np.sin(angle)
    local = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
    rotation = np.array([[c, -s], [s, c]])
    return local @ rotation.T + np.array([x, y])


def overlap(a, b, tolerance=1e-10):
    """SAT test: True if interiors overlap beyond numerical tolerance.

    Contact at an edge or vertex is allowed. Tolerance is an absolute
    separation margin in projected coordinate units, not an area tolerance.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != (3,) or b.shape != (3,) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Each square must be three finite numbers')
    angles = [a[2], b[2]]
    axes = []
    for t in angles:
        c, s = np.cos(t), np.sin(t)
        axes.extend(((c, s), (-s, c)))
    delta = b[:2] - a[:2]
    for axis in axes:
        axis = np.asarray(axis)
        center_distance = abs(float(np.dot(delta, axis)))
        radius = 0.0
        for t in angles:
            u = np.array([np.cos(t), np.sin(t)])
            v = np.array([-np.sin(t), np.cos(t)])
            radius += .5 * (abs(float(np.dot(axis, u))) + abs(float(np.dot(axis, v))))
        if center_distance >= radius - tolerance:
            return False
    return True
