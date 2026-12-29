"""Discover four-corner rectangular blocks surrounding one rotated square."""
import argparse
import json
import math
import time
import numpy as np
from scipy.optimize import differential_evolution
from src.portfolio import Portfolio
from src.scoring import container_length
from src.validator import validate_packing


def frame(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, s], [-s, c]])


def penetration(a, b):
    ua, ub = frame(a[2]), frame(b[2])
    d = b[:2] - a[:2]
    return min(0.5*np.abs(ua @ ax).sum() + 0.5*np.abs(ub @ ax).sum() - abs(d @ ax)
               for ax in np.vstack((ua, ub)))


def candidates(n, max_structures, seed):
    # Each corner block is a nonempty rectangle of unit squares.
    width = math.ceil(math.sqrt(n))
    rectangles = [(w, h) for w in range(1, width+1)
                  for h in range(1, width+1) if w*h <= n-4]
    structures = []
    for a in rectangles:
        for b in rectangles:
            for c in rectangles:
                remaining = n - 1 - a[0]*a[1] - b[0]*b[1] - c[0]*c[1]
                if remaining <= 0:
                    continue
                for d in rectangles:
                    if d[0]*d[1] == remaining:
                        structures.append((a,b,c,d))
    rng = np.random.default_rng(seed+n)
    rng.shuffle(structures)
    return structures[:max_structures], len(structures)


def layout(structure, L, cx, cy, angle):
    blocks = []
    for idx, (w,h) in enumerate(structure):
        right = idx in (1,3)
        top = idx in (2,3)
        ox = L-w if right else 0.
        oy = L-h if top else 0.
        for i in range(w):
            for j in range(h):
                blocks.append([ox+i+.5, oy+j+.5, 0.])
    blocks.append([cx, cy, angle])
    return np.asarray(blocks)


def collision_energy(a):
    e = 0.
    for i in range(len(a)):
        for j in range(i+1, len(a)):
            d = penetration(a[i], a[j])
            if d > 0:
                e += d*d
    return e


def solve(n, max_structures=20, maxiter=25, seed=27, save=False):
    if not 5 <= n <= 30:
        raise ValueError('Pilot supports 5 <= n <= 30')
    portfolio = Portfolio()
    before = container_length(portfolio.get(n))
    structures, available = candidates(n, max_structures, seed)
    best = None
    best_L = before
    closest = float('inf')
    start = time.monotonic()
    for structure in structures:
        min_side = max(math.sqrt(n), *(max(w,h) for w,h in structure))
        if min_side >= before:
            continue
        def objective(z):
            L, fx, fy, theta = z
            a = layout(structure, L, fx*L, fy*L, theta)
            h = (abs(math.cos(theta))+abs(math.sin(theta)))/2
            outside = (max(0., h-fx*L)**2 + max(0., fx*L+h-L)**2 +
                       max(0., h-fy*L)**2 + max(0., fy*L+h-L)**2)
            return L + 200. * (collision_energy(a) + outside)
        result = differential_evolution(objective,
                    [(min_side+1e-5, before), (.15,.85), (.15,.85), (-math.pi/4,math.pi/4)],
                    maxiter=maxiter, popsize=5, seed=seed+n, polish=False)
        L, fx, fy, theta = result.x
        a = layout(structure, L, fx*L, fy*L, theta)
        closest = min(closest, collision_energy(a))
        a[:, :2] *= 1.0000001
        if container_length(a) >= best_L - 1e-9:
            continue
        try:
            validate_packing(a, tolerance=-1e-8)
        except ValueError:
            continue
        best, best_L = a, container_length(a)
    updated = False
    if save and best is not None:
        updated, _, _ = portfolio.add(n, best, 'block_discovery_v27')
    return {'n':n, 'before_L':before, 'candidate_L':best_L,
            'improved':best is not None, 'tested_structures':len(structures),
            'available_structures':available,
            'minimum_collision_energy':closest if math.isfinite(closest) else None,
            'portfolio_updated':updated,
            'elapsed_seconds':round(time.monotonic()-start,2)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--puzzles',nargs='+',type=int,default=[5,11])
    p.add_argument('--structures',type=int,default=20)
    p.add_argument('--maxiter',type=int,default=25)
    p.add_argument('--seed',type=int,default=27)
    p.add_argument('--save',action='store_true')
    a=p.parse_args()
    if a.structures<1 or a.maxiter<1:
        p.error('structures and maxiter must be positive')
    for n in a.puzzles:
        print(json.dumps(solve(n,a.structures,a.maxiter,a.seed,a.save)),flush=True)
    if not a.save:
        print('Dry run only; no portfolio updates or Kaggle submission.')


if __name__=='__main__':
    main()
