"""Pack reusable five-square motifs as rigid groups with independent rotations."""
import argparse
import json
import math
import time
import numpy as np
from scipy.optimize import differential_evolution
from src.portfolio import Portfolio
from src.scoring import container_length
from src.validator import validate_packing


def axes(t):
    c,s=math.cos(t),math.sin(t)
    return np.array([[c,s],[-s,c]])


def penetration(a,b):
    ua,ub=axes(a[2]),axes(b[2])
    d=b[:2]-a[:2]
    return min(.5*np.abs(ua@ax).sum()+.5*np.abs(ub@ax).sum()-abs(d@ax)
               for ax in np.vstack((ua,ub)))


def motif_from_portfolio():
    a=Portfolio().get(5).copy()
    validate_packing(a,tolerance=-1e-8)
    a[:,:2]-=a[:,:2].mean(axis=0)
    return a


def build(motif, n, groups):
    """groups is (k,3): translation x,y and rigid rotation for each group."""
    k=n//5
    blocks=[]
    for i in range(k):
        x,y,theta=groups[i]
        c,s=math.cos(theta),math.sin(theta)
        R=np.array([[c,-s],[s,c]])
        b=motif.copy()
        b[:,:2]=b[:,:2]@R.T+np.array([x,y])
        b[:,2]+=theta
        blocks.append(b)
    for i in range(n-5*k):
        blocks.append(groups[k+i].reshape(1,3))
    return np.vstack(blocks)


def violation(a,side,margin=1e-6):
    h=(np.abs(np.cos(a[:,2]))+np.abs(np.sin(a[:,2])))/2
    lo=a[:,:2]-h[:,None]
    hi=a[:,:2]+h[:,None]
    energy=float((np.maximum(margin-lo,0)**2+
                  np.maximum(hi-(side-margin),0)**2).sum())
    for i in range(len(a)):
        for j in range(i+1,len(a)):
            d=penetration(a[i],a[j])+margin
            if d>0:
                energy+=d*d
    return energy


def run(n,shrink,maxiter,popsize,seed,save):
    if n not in (11,18,27):
        raise ValueError('Pilot supports n=11,18,27')
    portfolio=Portfolio()
    before=container_length(portfolio.get(n))
    target=before-shrink
    if target<=math.sqrt(n):
        raise ValueError('Target at/below area lower bound')
    motif=motif_from_portfolio()
    k=n//5
    num_groups=k+(n-5*k)
    bounds=[(0.,target),(0.,target),(-math.pi/4,math.pi/4)]*num_groups
    def objective(z):
        a=build(motif,n,z.reshape(num_groups,3))
        return violation(a,target)
    start=time.monotonic()
    res=differential_evolution(objective,bounds,maxiter=maxiter,
                               popsize=popsize,seed=seed+n,polish=False)
    candidate=build(motif,n,res.x.reshape(num_groups,3))
    feasible=False
    updated=False
    try:
        validate_packing(candidate,tolerance=-1e-8)
        h=(np.abs(np.cos(candidate[:,2]))+np.abs(np.sin(candidate[:,2])))/2
        feasible=bool(np.all(candidate[:,:2]-h[:,None]>=0) and
                      np.all(candidate[:,:2]+h[:,None]<=target) and
                      container_length(candidate)<before-1e-9)
    except ValueError:
        pass
    if feasible and save:
        updated,_,_=portfolio.add(n,candidate,'motif_search_v33')
    return {'n':n,'motifs':k,'independent_squares':n-5*k,
            'before_L':before,'target_L':target,
            'best_violation':float(res.fun),'feasible_improvement':feasible,
            'portfolio_updated':updated,
            'elapsed_seconds':round(time.monotonic()-start,2)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--puzzles',nargs='+',type=int,default=[11])
    p.add_argument('--shrink',type=float,default=.05)
    p.add_argument('--maxiter',type=int,default=20)
    p.add_argument('--popsize',type=int,default=4)
    p.add_argument('--seed',type=int,default=33)
    p.add_argument('--save',action='store_true')
    a=p.parse_args()
    if a.shrink<=0 or a.maxiter<1 or a.popsize<2:
        p.error('shrink>0, maxiter>=1, popsize>=2 required')
    for n in a.puzzles:
        print(json.dumps(run(n,a.shrink,a.maxiter,a.popsize,a.seed,a.save)),flush=True)
    if not a.save:
        print('Dry run only; no portfolio updates or Kaggle submission.')


if __name__=='__main__':
    main()
