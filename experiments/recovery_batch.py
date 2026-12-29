"""Recover feasible packings from perturbed known seeds with SLSQP."""
import argparse
import json
import math
import numpy as np
from scipy.optimize import minimize
from src.portfolio import Portfolio
from src.scoring import container_length
from src.validator import validate_packing


def frame(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c,s],[-s,c]])


def active_separation(a, b):
    """Return signed separating axis and required center distance."""
    ua, ub = frame(a[2]), frame(b[2])
    delta = b[:2] - a[:2]
    best = None
    for axis in np.vstack((ua, ub)):
        reach = .5*np.abs(ua @ axis).sum() + .5*np.abs(ub @ axis).sum()
        signed = axis if delta @ axis >= 0 else -axis
        depth = reach - delta @ signed
        if best is None or depth < best[0]:
            best = (depth, signed, reach)
    return best[1], best[2]


def repair(perturbed, side, rounds=5, margin=1e-6):
    """Keep angles fixed; sequentially update pairwise separating axes."""
    a = perturbed.copy()
    n = len(a)
    anchor = perturbed[:, :2].copy()
    for _ in range(rounds):
        constraints = []
        for i in range(n):
            for j in range(i+1,n):
                axis, reach = active_separation(a[i],a[j])
                constraints.append((i,j,axis,reach+margin))
        h = (np.abs(np.cos(a[:,2])) + np.abs(np.sin(a[:,2]))) / 2
        bounds = [(h[i]+margin, side-h[i]-margin) for i in range(n) for _ in range(2)]
        if any(lo >= hi for lo,hi in bounds):
            return None
        def fun(z):
            xy = z.reshape(n,2)
            return float(np.sum((xy-anchor)**2))
        def jac(z):
            return (2*(z.reshape(n,2)-anchor)).ravel()
        def inequalities(z):
            xy = z.reshape(n,2)
            return np.array([(xy[j]-xy[i])@axis - reach
                             for i,j,axis,reach in constraints])
        result = minimize(fun, a[:,:2].ravel(), jac=jac,
                          constraints={'type':'ineq','fun':inequalities},
                          bounds=bounds, method='SLSQP',
                          options={'maxiter':250,'ftol':1e-11})
        a[:,:2] = result.x.reshape(n,2)
        try:
            validate_packing(a,tolerance=-1e-8)
            h = (np.abs(np.cos(a[:,2])) + np.abs(np.sin(a[:,2]))) / 2
            if np.all(a[:,:2]-h[:,None]>=0) and np.all(a[:,:2]+h[:,None]<=side):
                return a
        except ValueError:
            pass
    return None


def benchmark(n, trials, position_noise, angle_noise, slack, seed):
    p = Portfolio()
    known = p.get(n)
    validate_packing(known,tolerance=-1e-8)
    baseline = container_length(known)
    rng = np.random.default_rng(seed+n)
    recovered = 0
    best_L = None
    for _ in range(trials):
        a = known.copy()
        a[:,:2] += rng.normal(0,position_noise,(n,2))
        a[:,2] += rng.normal(0,angle_noise,n)
        result = repair(a,baseline+slack)
        if result is not None:
            recovered += 1
            L = container_length(result)
            best_L = L if best_L is None else min(best_L,L)
    return {'n':n,'trials':trials,'recovered':recovered,
            'recovery_rate':recovered/trials,'best_recovered_L':best_L,
            'baseline_L':baseline,'allowed_side':baseline+slack,
            'position_noise':position_noise,'angle_noise':angle_noise}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--puzzles',nargs='+',type=int,default=[5,10])
    p.add_argument('--trials',type=int,default=10)
    p.add_argument('--position-noise',type=float,default=.02)
    p.add_argument('--angle-noise',type=float,default=.01)
    p.add_argument('--slack',type=float,default=.15)
    p.add_argument('--seed',type=int,default=30)
    a=p.parse_args()
    if a.trials<1 or a.position_noise<0 or a.angle_noise<0 or a.slack<0:
        p.error('Invalid trial/noise/slack settings')
    for n in a.puzzles:
        if not 2<=n<=30:
            p.error('Pilot supports 2 <= n <= 30')
        print(json.dumps(benchmark(n,a.trials,a.position_noise,
                                   a.angle_noise,a.slack,a.seed)),flush=True)
    print('Read-only benchmark; no portfolio updates or Kaggle submission.')


if __name__=='__main__':
    main()
