"""Feasible-only geometric compaction using single and group translations.

The current method preserves square rotations. It is a baseline for testing
coordinated moves, not a general-purpose globally optimal packing solver.
"""
import time
import numpy as np
from .scoring import container_length
from .validator import validate_packing


def valid(a, clearance=0.0):
    try:
        validate_packing(a, tolerance=-clearance)
        return True
    except ValueError:
        return False


def compact(start, steps=2000, seed=42, clearance=1e-8):
    a = np.asarray(start, dtype=float)
    if a.ndim != 2 or a.shape[1] != 3 or len(a) < 1 or not np.isfinite(a).all():
        raise ValueError('Expected finite nonempty (n,3) placement')
    if steps < 1 or not 0 <= clearance <= 1e-3:
        raise ValueError('Invalid steps or clearance')
    # A grid baseline is valid with touching squares. It may not meet the
    # stricter clearance required for newly accepted configurations.
    if not valid(a, 0.0):
        raise ValueError('Starting placement overlaps')
    rng = np.random.default_rng(seed)
    best = a.copy()
    best_L = container_length(best)
    accepted = 0
    checked = 0
    start_time = time.perf_counter()
    for k in range(steps):
        trial = best.copy()
        n = len(trial)
        # Move one square, a random subset, or all squares near one edge.
        mode = k % 3
        if mode == 0:
            ids = np.array([rng.integers(n)])
        elif mode == 1:
            size = int(rng.integers(1, min(n, max(2, n//2))+1))
            ids = rng.choice(n, size=size, replace=False)
        else:
            axis = int(rng.integers(2))
            positions = trial[:,axis]
            cutoff = float(np.quantile(positions, rng.choice([.2,.8])))
            ids = np.where(positions <= cutoff)[0] if rng.random()<.5 else np.where(positions >= cutoff)[0]
        scale = .5 * (0.02/.5)**(k/max(steps-1,1))
        delta = rng.normal(0,scale,size=2)
        # Bias half of proposals toward the bounding-box center.
        if rng.random() < .5:
            center = (trial[:,:2].max(axis=0)+trial[:,:2].min(axis=0))/2
            direction = center-trial[ids,:2].mean(axis=0)
            norm = np.linalg.norm(direction)
            if norm > 1e-12:
                delta = direction/norm * abs(rng.normal(0,scale))
        trial[ids,:2] += delta
        L = container_length(trial)
        # Only spend collision-check time on improvements.
        if L >= best_L-1e-9:
            continue
        checked += 1
        if valid(trial, clearance):
            best, best_L = trial, L
            accepted += 1
    return best, {'seed':seed,'steps':steps,'accepted_improvements':accepted,
                  'collision_checks':checked,'elapsed_seconds':time.perf_counter()-start_time,
                  'initial_L':container_length(a),'best_L':best_L}
