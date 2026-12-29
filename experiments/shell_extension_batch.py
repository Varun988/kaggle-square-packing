"""Extend n=p^2+1 seed packings with a top/right unit-square shell."""
import argparse
import json
import math
import numpy as np
from src.portfolio import Portfolio
from src.scoring import container_length
from src.validator import validate_packing


def shell(base, p, corner=False, dilation=1e-7):
    """Build n=(p+1)^2+2 (or +3) from a p^2+1 seed.

    The seed must fit a side < p+1, leaving room for p+1 units
    along each newly added top/right strip.
    """
    base = np.asarray(base, dtype=float).copy()
    if base.shape != (p * p + 1, 3):
        raise ValueError('Seed must contain p^2+1 squares')
    h = (np.abs(np.cos(base[:, 2])) + np.abs(np.sin(base[:, 2]))) / 2
    base[:, 0] -= np.min(base[:, 0] - h)
    base[:, 1] -= np.min(base[:, 1] - h)
    L = container_length(base)
    if not L < p + 1 - 1e-6:
        raise ValueError('Seed must fit inside side p+1 with room to spare')
    extra = []
    for i in range(p + 1):
        extra.append([i + 0.5, L + 0.5, 0.])
        extra.append([L + 0.5, i + 0.5, 0.])
    if corner:
        extra.append([L + 0.5, L + 0.5, 0.])
    candidate = np.vstack((base, np.asarray(extra)))
    candidate[:, :2] *= 1 + dilation
    validate_packing(candidate, tolerance=-1e-8)
    return candidate


def run(q_min=3, q_max=31, save=False):
    portfolio = Portfolio()
    accepted = 0
    gain = 0.0
    for q in range(q_min, q_max + 1):
        p = q - 1
        seed = portfolio.get(p * p + 1)
        for corner in (False, True):
            n = q * q + (3 if corner else 2)
            if n > 1000:
                continue
            old_L = container_length(portfolio.get(n))
            try:
                candidate = shell(seed, p, corner)
                new_L = container_length(candidate)
                improved = new_L < old_L - 1e-9
                saved = False
                if improved and save:
                    saved, _, _ = portfolio.add(n, candidate, 'shell_extension_v22')
                if improved:
                    accepted += 1
                    gain += (old_L - new_L) / math.sqrt(n)
                print(json.dumps({'n': n, 'before_L': old_L,
                                  'candidate_L': new_L, 'improved': improved,
                                  'saved': saved}), flush=True)
            except ValueError as exc:
                print(json.dumps({'n': n, 'error': str(exc)}), flush=True)
    print(json.dumps({'improving_candidates': accepted,
                      'potential_score_gain': gain,
                      'portfolio_updated': save}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--q-min', type=int, default=3)
    p.add_argument('--q-max', type=int, default=31)
    p.add_argument('--save', action='store_true')
    a = p.parse_args()
    if a.q_min < 3 or a.q_max < a.q_min or a.q_max > 31:
        p.error('Require 3 <= q-min <= q-max <= 31')
    run(a.q_min, a.q_max, a.save)
    if not a.save:
        print('Dry run only: no portfolio updates or Kaggle submission.')


if __name__ == '__main__':
    main()
