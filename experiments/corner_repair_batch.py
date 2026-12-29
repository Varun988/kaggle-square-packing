"""Repair the two-strip corner conflict by optimizing a small boundary group."""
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
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, s], [-s, c]])


def penetration(a, b):
    ua, ub = axes(a[2]), axes(b[2])
    delta = b[:2] - a[:2]
    return min(0.5 * np.abs(ua @ axis).sum() +
               0.5 * np.abs(ub @ axis).sum() - abs(delta @ axis)
               for axis in np.vstack((ua, ub)))


def shell_seed(portfolio, q):
    p = q - 1
    a = portfolio.get(p*p + 1).copy()
    h = (np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2]))) / 2
    a[:, 0] -= np.min(a[:, 0] - h)
    a[:, 1] -= np.min(a[:, 1] - h)
    L = container_length(a)
    if L >= p + 1 - 1e-6:
        raise ValueError('Seed too wide for shell')
    extra = []
    for i in range(q):
        extra.extend(([i + .5, L + .5, 0.], [L + .5, i + .5, 0.]))
    return np.vstack((a, extra)), L + 1


def violation(a, side, selected):
    h = (np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2]))) / 2
    lo = a[:, :2] - h[:, None]
    hi = a[:, :2] + h[:, None]
    boundary = np.maximum(1e-7 - lo[selected], 0.) ** 2
    boundary += np.maximum(hi[selected] - (side - 1e-7), 0.) ** 2
    loss = float(boundary.sum())
    chosen = set(selected)
    for i in selected:
        for j in range(len(a)):
            if i == j or (j in chosen and j < i):
                continue
            depth = penetration(a[i], a[j]) + 1e-7
            if depth > 0:
                loss += depth * depth
    return loss


def solve(q, maxiter, popsize, seed, save):
    if not 3 <= q <= 15:
        raise ValueError('Pilot supports 3 <= q <= 15')
    portfolio = Portfolio()
    n = q*q + 2
    before = container_length(portfolio.get(n))
    base, target = shell_seed(portfolio, q)
    # Optimize the last three top/right pairs, not the whole packing.
    selected = list(range(len(base) - 2*min(3, q), len(base)))
    bounds = []
    for i in selected:
        x, y, _ = base[i]
        bounds.extend([(max(0., x - 0.8), min(target, x + 0.8)),
                       (max(0., y - 0.8), min(target, y + 0.8)),
                       (-math.pi / 4, math.pi / 4)])
    def objective(z):
        a = base.copy()
        a[selected] = z.reshape(-1, 3)
        return violation(a, target, selected)
    start = time.monotonic()
    result = differential_evolution(objective, bounds, maxiter=maxiter,
                                    popsize=popsize, seed=seed + q,
                                    polish=False, tol=1e-8)
    candidate = base.copy()
    candidate[selected] = result.x.reshape(-1, 3)
    valid = False
    try:
        validate_packing(candidate, tolerance=-1e-8)
        h = (np.abs(np.cos(candidate[:, 2])) + np.abs(np.sin(candidate[:, 2]))) / 2
        valid = bool(np.all(candidate[:, :2] - h[:, None] >= 0) and
                     np.all(candidate[:, :2] + h[:, None] <= target))
    except ValueError:
        pass
    updated = False
    if valid and container_length(candidate) < before - 1e-9 and save:
        updated, _, _ = portfolio.add(n, candidate, 'corner_repair_v24')
    return {'n': n, 'before_L': before, 'target_L': target,
            'best_violation': float(result.fun), 'feasible': valid,
            'candidate_L': container_length(candidate) if valid else None,
            'portfolio_updated': updated,
            'elapsed_seconds': round(time.monotonic()-start, 2)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--q', nargs='+', type=int, default=[5, 6])
    p.add_argument('--maxiter', type=int, default=50)
    p.add_argument('--popsize', type=int, default=5)
    p.add_argument('--seed', type=int, default=24)
    p.add_argument('--save', action='store_true')
    a = p.parse_args()
    if a.maxiter < 1 or a.popsize < 2:
        p.error('maxiter >=1, popsize >=2 required')
    for q in a.q:
        print(json.dumps(solve(q, a.maxiter, a.popsize, a.seed, a.save)), flush=True)
    if not a.save:
        print('Dry run only; portfolio unchanged. No Kaggle submission.')


if __name__ == '__main__':
    main()
