"""Experimental hybrid optimizer; accepts only collision-free improvements."""
import numpy as np
from scipy.optimize import minimize
from .optimizer import anneal, _energy
from .packing import grid_packing
from .scoring import container_length
from .validator import validate_packing


def is_safe(a, clearance=1e-8):
    try:
        validate_packing(a, tolerance=-clearance)
        return True
    except ValueError:
        return False


def refine(start, maxiter=120, clearance=1e-8):
    """Powell local search on penalty objective; only return safe improvements.

    Powell handles the nonsmooth max/abs terms without gradients.
    It can return invalid placements, which are always rejected.
    """
    a = np.asarray(start, dtype=float)
    n = len(a)
    if a.shape != (n, 3) or not np.isfinite(a).all():
        raise ValueError('Expected finite (n,3) placement')
    best = a.copy()
    best_L = container_length(best)
    # Relative bounds avoid huge drifting translations and angles.
    x0 = a.ravel()
    bounds = []
    for i in range(n):
        bounds.extend([(a[i,0]-1.0, a[i,0]+1.0),
                       (a[i,1]-1.0, a[i,1]+1.0),
                       (a[i,2]-0.8, a[i,2]+0.8)])
    for weight in (30.0, 150.0):
        result = minimize(lambda z: _energy(z.reshape(n,3), penalty=weight),
                          x0, method='Powell', bounds=bounds,
                          options={'maxiter': maxiter, 'xtol': 1e-5, 'ftol': 1e-7})
        candidate = result.x.reshape(n,3)
        L = container_length(candidate)
        if L < best_L - 1e-9 and is_safe(candidate, clearance):
            best, best_L = candidate.copy(), L
        # A second pass begins at the best valid solution, not an invalid one.
        x0 = best.ravel()
    return best


def hybrid(n, seeds=(42,100,200), steps=5000, maxiter=120, clearance=1e-8):
    if not 1 <= n <= 30 or steps < 1 or maxiter < 1 or not seeds:
        raise ValueError('Require 1 <= n <= 30, positive steps/iterations and seeds')
    baseline = grid_packing(n)
    best = baseline.copy()
    best_L = container_length(best)
    winning_seed = None
    log = []
    for seed in seeds:
        initial, info = anneal(n=n, steps=steps, seed=int(seed))
        refined = refine(initial, maxiter=maxiter, clearance=clearance)
        for method, candidate in (('anneal', initial), ('refined', refined)):
            L = container_length(candidate)
            safe = is_safe(candidate, clearance)
            improved = bool(safe and L < best_L - 1e-9)
            if improved:
                best, best_L, winning_seed = candidate.copy(), L, int(seed)
            log.append({'seed': int(seed), 'method': method, 'L': float(L),
                        'safe': bool(safe), 'new_best': improved})
    validate_packing(best, tolerance=0.0)
    return best, winning_seed, log
