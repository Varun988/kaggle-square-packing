"""Soft-to-hard collision penalty search for small puzzles."""
import argparse
import json
import math
import numpy as np
from scipy.optimize import minimize
from src.portfolio import Portfolio
from src.scoring import container_length
from src.validator import validate_packing


def penetration(a, b):
    ca, sa = np.cos(a[2]), np.sin(a[2])
    cb, sb = np.cos(b[2]), np.sin(b[2])
    ua = np.array([[ca, sa], [-sa, ca]])
    ub = np.array([[cb, sb], [-sb, cb]])
    delta = b[:2] - a[:2]
    depths = []
    for axis in np.vstack((ua, ub)):
        ra = 0.5 * np.abs(ua @ axis).sum()
        rb = 0.5 * np.abs(ub @ axis).sum()
        depths.append(ra + rb - abs(delta @ axis))
    return min(depths)


def collision_energy(a, margin=1e-6):
    total = 0.0
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            d = max(0.0, penetration(a[i], a[j]) + margin)
            total += d * d
    return total


def objective(x, n, weight):
    a = x.reshape(n, 3)
    return container_length(a) + weight * collision_energy(a)


def run(n, attempts, maxfev, seed, save):
    if not 2 <= n <= 40:
        raise ValueError('Pilot supports 2 <= n <= 40')
    portfolio = Portfolio()
    best = portfolio.get(n)
    before = container_length(best)
    best_L = before
    rng = np.random.default_rng(seed + n)
    valid = 0
    min_penalty = float('inf')
    min_raw_L = float('inf')
    for attempt in range(attempts):
        a = best.copy()
        a[:, :2] += rng.normal(0, 0.15, (n, 2))
        a[:, 2] += rng.normal(0, 0.10, n)
        for weight in (3.0, 30.0, 300.0):
            result = minimize(objective, a.ravel(), args=(n, weight),
                              method='Powell', options={'maxfev': maxfev,
                                                       'xtol': 1e-4, 'ftol': 1e-5})
            a = result.x.reshape(n, 3)
        min_penalty = min(min_penalty, collision_energy(a, 1e-8))
        min_raw_L = min(min_raw_L, container_length(a))
        candidate = a.copy()
        candidate[:, :2] *= 1.000001
        try:
            validate_packing(candidate, tolerance=-1e-8)
        except ValueError:
            continue
        valid += 1
        L = container_length(candidate)
        if L < best_L - 1e-9:
            if save:
                accepted, _, _ = portfolio.add(n, candidate, 'continuation_v19')
                if not accepted:
                    continue
            best, best_L = candidate, L
    return {'n': n, 'initial_L': before, 'final_L': best_L,
            'score_gain': (before - best_L) / math.sqrt(n),
            'valid_candidates': valid, 'attempts': attempts,
            'minimum_collision_energy': min_penalty,
            'smallest_unvalidated_L': min_raw_L,
            'portfolio_updated': bool(save and best_L < before - 1e-9)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--puzzles', type=int, nargs='+', default=[6, 7])
    p.add_argument('--attempts', type=int, default=2)
    p.add_argument('--maxfev', type=int, default=1200)
    p.add_argument('--seed', type=int, default=19)
    p.add_argument('--save', action='store_true')
    args = p.parse_args()
    if args.attempts < 1 or args.maxfev < 50:
        p.error('attempts must be >=1 and maxfev >=50')
    for n in args.puzzles:
        print(json.dumps(run(n, args.attempts, args.maxfev, args.seed, args.save)), flush=True)
    if not args.save:
        print('Dry run: no portfolio updates or Kaggle submission.')


if __name__ == '__main__':
    main()
