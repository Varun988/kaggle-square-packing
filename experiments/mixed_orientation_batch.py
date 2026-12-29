"""Differential-evolution pilot: independently rotated squares in a fixed box."""
import argparse
import json
import math
import time
import numpy as np
from scipy.optimize import differential_evolution
from src.portfolio import Portfolio
from src.scoring import container_length
from src.validator import validate_packing


def axes(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, s], [-s, c]])


def penetration(a, b):
    ua, ub = axes(a[2]), axes(b[2])
    d = b[:2] - a[:2]
    return min(0.5 * np.abs(ua @ axis).sum() +
               0.5 * np.abs(ub @ axis).sum() - abs(d @ axis)
               for axis in np.vstack((ua, ub)))


def violations(a, side, margin=1e-6):
    h = (np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2]))) / 2
    low = a[:, :2] - h[:, None]
    high = a[:, :2] + h[:, None]
    boundary = np.maximum(margin - low, 0) ** 2
    boundary += np.maximum(high - (side - margin), 0) ** 2
    pair = 0.0
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            pair += max(0.0, penetration(a[i], a[j]) + margin) ** 2
    return float(np.sum(boundary) + pair)


def solve(n, shrink, maxiter, popsize, seed, save):
    if not 2 <= n <= 20:
        raise ValueError('Pilot supports 2 <= n <= 20')
    portfolio = Portfolio()
    baseline = portfolio.get(n)
    before = container_length(baseline)
    target = before - shrink
    if target <= 1:
        raise ValueError('Target container is too small')
    # All squares may rotate independently. This is not a rigid lattice rotation.
    bounds = [(0., target), (0., target), (-math.pi / 4, math.pi / 4)] * n
    start = time.monotonic()
    result = differential_evolution(
        lambda z: violations(z.reshape(n, 3), target),
        bounds=bounds, maxiter=maxiter, popsize=popsize,
        seed=seed + n, polish=False, updating='immediate',
        tol=1e-7, atol=0., workers=1,
    )
    candidate = result.x.reshape(n, 3)
    feasible = False
    try:
        validate_packing(candidate, tolerance=-1e-8)
        h = (np.abs(np.cos(candidate[:, 2])) + np.abs(np.sin(candidate[:, 2]))) / 2
        feasible = bool(np.all(candidate[:, :2] - h[:, None] >= 0) and
                        np.all(candidate[:, :2] + h[:, None] <= target))
    except ValueError:
        pass
    updated = False
    if feasible and container_length(candidate) < before - 1e-9 and save:
        updated, _, _ = portfolio.add(n, candidate, 'mixed_orientation_v21')
    return {'n': n, 'before_L': before, 'target_L': target,
            'best_violation': float(result.fun), 'feasible': feasible,
            'candidate_L': container_length(candidate) if feasible else None,
            'portfolio_updated': updated,
            'elapsed_seconds': round(time.monotonic() - start, 2)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--puzzles', nargs='+', type=int, default=[6, 7])
    p.add_argument('--shrink', type=float, default=0.05)
    p.add_argument('--maxiter', type=int, default=40)
    p.add_argument('--popsize', type=int, default=5)
    p.add_argument('--seed', type=int, default=21)
    p.add_argument('--save', action='store_true')
    a = p.parse_args()
    if not 0 < a.shrink < 1 or a.maxiter < 1 or a.popsize < 2:
        p.error('shrink must be in (0,1), maxiter >= 1, popsize >= 2')
    for n in a.puzzles:
        print(json.dumps(solve(n, a.shrink, a.maxiter, a.popsize, a.seed, a.save)), flush=True)
    if not a.save:
        print('Dry run only; portfolio unchanged. No Kaggle submission.')


if __name__ == '__main__':
    main()
