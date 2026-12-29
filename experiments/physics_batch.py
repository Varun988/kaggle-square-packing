"""Physics-inspired rigid square relaxation in a compressed container."""
import argparse
import json
import math
import time
import numpy as np
from src.portfolio import Portfolio
from src.scoring import container_length
from src.validator import validate_packing


def frame(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, s], [-s, c]])


def separating_push(a, b, clearance=1e-7):
    """SAT minimum translation vector for a pair, or None if separated."""
    ua, ub = frame(a[2]), frame(b[2])
    d = b[:2] - a[:2]
    best = float('inf')
    axis_best = None
    for axis in np.vstack((ua, ub)):
        reach = 0.5 * np.abs(ua @ axis).sum() + 0.5 * np.abs(ub @ axis).sum()
        depth = reach + clearance - abs(d @ axis)
        if depth <= 0:
            return None
        if depth < best:
            best = depth
            axis_best = axis * (1.0 if d @ axis >= 0 else -1.0)
    return best * axis_best


def outside(a, side, margin=1e-7):
    h = (np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2]))) / 2
    lo = a[:, :2] - h[:, None]
    hi = a[:, :2] + h[:, None]
    return float((np.maximum(margin - lo, 0) ** 2 +
                  np.maximum(hi - (side - margin), 0) ** 2).sum())


def overlap_energy(a):
    e = 0.0
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            push = separating_push(a[i], a[j])
            if push is not None:
                e += float(push @ push)
    return e


def relax(a, side, steps, rng, rotation_noise=0.015):
    a = a.copy()
    n = len(a)
    # Compress all centers, preserving their relative positions as a seed.
    h = (np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2]))) / 2
    low = np.min(a[:, :2] - h[:, None], axis=0)
    a[:, :2] -= low
    old = container_length(a)
    a[:, :2] = (a[:, :2] - old / 2) * (side / old) + side / 2
    best_e = float('inf')
    best = a.copy()
    for step in range(steps):
        if step % 80 == 0 and step > 0:
            i = int(rng.integers(n))
            a[i, 2] += float(rng.normal(0, rotation_noise))
            a[i, 2] = (a[i, 2] + math.pi / 4) % (math.pi / 2) - math.pi / 4
        order = rng.permutation(n)
        for ii in range(n):
            i = int(order[ii])
            for jj in range(ii + 1, n):
                j = int(order[jj])
                push = separating_push(a[i], a[j])
                if push is not None:
                    a[i, :2] -= 0.5 * push
                    a[j, :2] += 0.5 * push
        h = (np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2]))) / 2
        # Push squares back inside the container after each collision pass.
        for dim in (0, 1):
            a[:, dim] = np.maximum(a[:, dim], h + 1e-7)
            a[:, dim] = np.minimum(a[:, dim], side - h - 1e-7)
        if step % 20 == 0 or step == steps - 1:
            e = overlap_energy(a) + outside(a, side)
            if e < best_e:
                best_e, best = e, a.copy()
            if e < 1e-18:
                break
    return best, best_e


def run(n, shrink, steps, restarts, seed, save):
    if not 2 <= n <= 30:
        raise ValueError('Pilot supports 2 <= n <= 30')
    portfolio = Portfolio()
    source = portfolio.get(n)
    before = container_length(source)
    side = before - shrink
    if side <= math.sqrt(n):
        raise ValueError('Target is at/below area lower bound')
    rng = np.random.default_rng(seed + n)
    best_energy = float('inf')
    valid = False
    updated = False
    start = time.monotonic()
    for _ in range(restarts):
        candidate, energy = relax(source, side, steps, rng)
        best_energy = min(best_energy, energy)
        try:
            validate_packing(candidate, tolerance=-1e-8)
            h = (np.abs(np.cos(candidate[:, 2])) + np.abs(np.sin(candidate[:, 2]))) / 2
            inside = np.all(candidate[:, :2] - h[:, None] >= 0) and np.all(candidate[:, :2] + h[:, None] <= side)
            if inside and container_length(candidate) < before - 1e-9:
                valid = True
                if save:
                    updated, _, _ = portfolio.add(n, candidate, 'physics_v25')
                break
        except ValueError:
            pass
    return {'n': n, 'before_L': before, 'target_L': side,
            'best_energy': best_energy, 'feasible': valid,
            'portfolio_updated': updated,
            'elapsed_seconds': round(time.monotonic()-start, 2)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--puzzles', nargs='+', type=int, default=[6, 11])
    p.add_argument('--shrink', type=float, default=0.03)
    p.add_argument('--steps', type=int, default=500)
    p.add_argument('--restarts', type=int, default=2)
    p.add_argument('--seed', type=int, default=25)
    p.add_argument('--save', action='store_true')
    a = p.parse_args()
    if a.shrink <= 0 or a.steps < 1 or a.restarts < 1:
        p.error('shrink, steps and restarts must be positive')
    for n in a.puzzles:
        print(json.dumps(run(n, a.shrink, a.steps, a.restarts, a.seed, a.save)), flush=True)
    if not a.save:
        print('Dry run only; no portfolio updates or Kaggle submission.')


if __name__ == '__main__':
    main()
