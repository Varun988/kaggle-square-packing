"""Combine rectangular-block structures with SLSQP feasibility repair."""
import argparse
import json
import math
import time
import numpy as np
from experiments.block_discovery_batch import candidates, layout
from experiments.recovery_batch import repair
from src.portfolio import Portfolio
from src.scoring import container_length
from src.validator import validate_packing


def pilot(n, structures=6, shrink=.05, seed=31, save=False):
    if not 5 <= n <= 30:
        raise ValueError('Pilot supports 5 <= n <= 30')
    portfolio = Portfolio()
    old_L = container_length(portfolio.get(n))
    target = old_L - shrink
    if target <= math.sqrt(n):
        raise ValueError('Target is at/below area lower bound')
    # Sample a wider deterministic pool, then filter before limiting trials.
    pool, available = candidates(n, max(200, structures * 30), seed)
    eligible = [shape for shape in pool
                if all(w <= target and h <= target for w, h in shape)]
    shapes = eligible[:structures]
    attempts = 0
    feasible = 0
    best = None
    best_L = old_L
    start = time.monotonic()
    for shape in shapes:
        if any(w > target or h > target for w,h in shape):
            continue
        for angle, offset in ((math.pi/4,0.),(-math.pi/4,0.),
                              (math.pi/4,.10)):
            a = layout(shape,target,target*(.5+offset),target*.5,angle)
            attempts += 1
            repaired = repair(a,target,rounds=4)
            if repaired is None:
                continue
            validate_packing(repaired,tolerance=-1e-8)
            h = (np.abs(np.cos(repaired[:,2]))+np.abs(np.sin(repaired[:,2])))/2
            if not (np.all(repaired[:,:2]-h[:,None]>=0) and
                    np.all(repaired[:,:2]+h[:,None]<=target)):
                continue
            feasible += 1
            L = container_length(repaired)
            if L < best_L - 1e-9:
                best, best_L = repaired, L
    updated = False
    if save and best is not None:
        updated, _, _ = portfolio.add(n,best,'discover_repair_v31')
    return {'n':n,'before_L':old_L,'target_L':target,
            'structures_available':available,'eligible_in_pool':len(eligible),'structures_sampled':len(shapes),
            'repair_attempts':attempts,'feasible_candidates':feasible,
            'candidate_L':best_L,'score_gain':(old_L-best_L)/math.sqrt(n),
            'portfolio_updated':updated,
            'elapsed_seconds':round(time.monotonic()-start,2)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--puzzles',nargs='+',type=int,default=[11,18,27])
    p.add_argument('--structures',type=int,default=6)
    p.add_argument('--shrink',type=float,default=.05)
    p.add_argument('--seed',type=int,default=31)
    p.add_argument('--save',action='store_true')
    a=p.parse_args()
    if a.structures<1 or a.shrink<=0:
        p.error('structures and shrink must be positive')
    for n in a.puzzles:
        print(json.dumps(pilot(n,a.structures,a.shrink,a.seed,a.save)),flush=True)
    if not a.save:
        print('Dry run only; no portfolio updates or Kaggle submission.')


if __name__=='__main__':
    main()
