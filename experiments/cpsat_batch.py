"""Finite-placement CP-SAT model; SAT conflicts forbid geometric overlap."""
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


def overlaps(a, b, margin=1e-7):
    ua, ub = frame(a[2]), frame(b[2])
    d = b[:2] - a[:2]
    for axis in np.vstack((ua, ub)):
        reach = 0.5 * np.abs(ua @ axis).sum() + 0.5 * np.abs(ub @ axis).sum()
        if abs(d @ axis) >= reach + margin:
            return False
    return True


def placements(side, step=0.5, angles=(0., math.pi/4)):
    options = []
    for angle in angles:
        h = (abs(math.cos(angle)) + abs(math.sin(angle))) / 2
        # Coordinates sampled on a regular lattice; not arbitrary continuous centers.
        positions = np.arange(h + 1e-5, side - h - 1e-5 + 1e-9, step)
        for x in positions:
            for y in positions:
                options.append(np.array([x, y, angle]))
    return options


def solve(n, shrink=0.05, step=0.5, seconds=10., save=False):
    try:
        from ortools.sat.python import cp_model
    except ImportError as exc:
        raise SystemExit('Missing OR-Tools. Install: python -m pip install ortools') from exc
    if not 2 <= n <= 30:
        raise ValueError('Pilot supports 2 <= n <= 30')
    portfolio = Portfolio()
    old = container_length(portfolio.get(n))
    side = old - shrink
    if side <= math.sqrt(n):
        raise ValueError('Target must exceed area lower bound')
    options = placements(side, step)
    model = cp_model.CpModel()
    chosen = [model.NewBoolVar(f'p{i}') for i in range(len(options))]
    model.Add(sum(chosen) == n)
    conflicts = 0
    for i in range(len(options)):
        for j in range(i+1, len(options)):
            if overlaps(options[i], options[j]):
                model.Add(chosen[i] + chosen[j] <= 1)
                conflicts += 1
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_search_workers = 4
    start = time.monotonic()
    status = solver.Solve(model)
    valid = False
    updated = False
    new_L = None
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        candidate = np.array([options[i] for i in range(len(options))
                              if solver.BooleanValue(chosen[i])])
        validate_packing(candidate, tolerance=-1e-8)
        new_L = container_length(candidate)
        valid = new_L < old - 1e-9
        if valid and save:
            updated, _, _ = portfolio.add(n, candidate, 'cpsat_v26')
    return {'n': n, 'before_L': old, 'target_L': side,
            'placements': len(options), 'conflicts': conflicts,
            'solver_status': solver.StatusName(status),
            'feasible_improvement': valid, 'candidate_L': new_L,
            'portfolio_updated': updated,
            'elapsed_seconds': round(time.monotonic()-start, 2)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--puzzles', nargs='+', type=int, default=[11, 18])
    p.add_argument('--shrink', type=float, default=0.05)
    p.add_argument('--step', type=float, default=0.5)
    p.add_argument('--seconds', type=float, default=10.)
    p.add_argument('--save', action='store_true')
    a = p.parse_args()
    if not 0 < a.shrink < 1 or not 0.2 <= a.step <= 1 or a.seconds <= 0:
        p.error('shrink in (0,1), step in [0.2,1], seconds >0 required')
    for n in a.puzzles:
        print(json.dumps(solve(n, a.shrink, a.step, a.seconds, a.save)), flush=True)
    if not a.save:
        print('Dry run only; portfolio unchanged. No Kaggle submission.')


if __name__ == '__main__':
    main()
