"""Insert one square into an existing k^2+1 packing, then repair."""
import argparse
import json
import math
import time
import numpy as np
from experiments.recovery_batch import repair
from src.portfolio import Portfolio
from src.scoring import container_length
from src.validator import validate_packing


def insert_trials(n, trials=16, shrink=.05, seed=35, save=False):
    if n not in (11,18,27,38,51,66):
        raise ValueError('Supported targets: 11 18 27 38 51 66')
    portfolio=Portfolio()
    base=portfolio.get(n-1)
    validate_packing(base,tolerance=-1e-8)
    old_L=container_length(portfolio.get(n))
    target=old_L-shrink
    if target<=container_length(base) or target<=math.sqrt(n):
        raise ValueError('Target cannot contain the seed or violates area bound')
    rng=np.random.default_rng(seed+n)
    valid=0
    best=None
    best_L=old_L
    start=time.monotonic()
    # Candidate positions cover corners, central gaps, and random locations.
    centers=[(.6,.6),(.6,target-.6),(target-.6,.6),
             (target-.6,target-.6),(target/2,target/2)]
    for i in range(trials):
        if i<len(centers):
            x,y=centers[i]
        else:
            x,y=rng.uniform(.5,target-.5,size=2)
        theta=0. if i%2==0 else math.pi/4
        candidate=np.vstack((base,np.array([[x,y,theta]])))
        # All centers may move, but each square keeps its initial angle.
        repaired=repair(candidate,target,rounds=5)
        if repaired is None:
            continue
        validate_packing(repaired,tolerance=-1e-8)
        h=(np.abs(np.cos(repaired[:,2]))+np.abs(np.sin(repaired[:,2])))/2
        if not (np.all(repaired[:,:2]-h[:,None]>=0) and
                np.all(repaired[:,:2]+h[:,None]<=target)):
            continue
        valid+=1
        L=container_length(repaired)
        if L<best_L-1e-9:
            best,best_L=repaired,L
    updated=False
    if save and best is not None:
        updated,_,_=portfolio.add(n,best,'insertion_v35')
    return {'n':n,'source_n':n-1,'source_L':container_length(base),
            'before_L':old_L,'target_L':target,'trials':trials,
            'feasible_candidates':valid,'candidate_L':best_L,
            'score_gain':(old_L-best_L)/math.sqrt(n),
            'portfolio_updated':updated,
            'elapsed_seconds':round(time.monotonic()-start,2)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--puzzles',nargs='+',type=int,default=[11,18,27])
    p.add_argument('--trials',type=int,default=12)
    p.add_argument('--shrink',type=float,default=.05)
    p.add_argument('--seed',type=int,default=35)
    p.add_argument('--save',action='store_true')
    a=p.parse_args()
    if a.trials<1 or a.shrink<=0:
        p.error('trials and shrink must be positive')
    for n in a.puzzles:
        print(json.dumps(insert_trials(n,a.trials,a.shrink,a.seed,a.save)),flush=True)
    if not a.save:
        print('Dry run only; no portfolio updates or Kaggle submission.')


if __name__=='__main__':
    main()
