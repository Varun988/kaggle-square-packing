"""Search a staggered rotated strip beside an axis-aligned rectangular core."""
import argparse
import json
import math
import time
import numpy as np
from scipy.optimize import differential_evolution
from src.portfolio import Portfolio
from src.scoring import container_length
from src.validator import validate_packing


def frame(t):
    c,s=math.cos(t),math.sin(t)
    return np.array([[c,s],[-s,c]])


def penetration(a,b):
    ua,ub=frame(a[2]),frame(b[2])
    d=b[:2]-a[:2]
    return min(.5*np.abs(ua@ax).sum()+.5*np.abs(ub@ax).sum()-abs(d@ax)
               for ax in np.vstack((ua,ub)))


def layout(k,params):
    """Core (k-1)*k plus k+2 independently staggered rotated squares."""
    center_x,offset,dy,y0,theta=params
    core=[[i+.5,j+.5,0.] for i in range(k-1) for j in range(k)]
    strip=[]
    for i in range(k+2):
        x=center_x+(offset if i%2 else -offset)
        strip.append([x,y0+i*dy,theta if i%2 else -theta])
    return np.array(core+strip,dtype=float)


def energy(a,side,margin=1e-6):
    h=(np.abs(np.cos(a[:,2]))+np.abs(np.sin(a[:,2])))/2
    lo=a[:,:2]-h[:,None]
    hi=a[:,:2]+h[:,None]
    e=float((np.maximum(margin-lo,0)**2+
             np.maximum(hi-(side-margin),0)**2).sum())
    for i in range(len(a)):
        for j in range(i+1,len(a)):
            d=penetration(a[i],a[j])+margin
            if d>0:
                e+=d*d
    return e


def run(k,maxiter=35,popsize=5,seed=34,save=False):
    if not 3<=k<=10:
        raise ValueError('Pilot supports 3 <= k <= 10')
    n=k*k+2
    portfolio=Portfolio()
    before=container_length(portfolio.get(n))
    target=before-.05
    if target<=math.sqrt(n):
        raise ValueError('Target at/below area lower bound')
    bounds=[(k-.3,k+.25),(.15,.85),(.55,1.15),(.5,1.2),(0.,math.pi/4)]
    start=time.monotonic()
    result=differential_evolution(lambda z:energy(layout(k,z),target),bounds,
                                  maxiter=maxiter,popsize=popsize,
                                  seed=seed+k,polish=False)
    candidate=layout(k,result.x)
    candidate[:,:2]*=1.0000001
    valid=False
    updated=False
    try:
        validate_packing(candidate,tolerance=-1e-8)
        h=(np.abs(np.cos(candidate[:,2]))+np.abs(np.sin(candidate[:,2])))/2
        valid=bool(np.all(candidate[:,:2]-h[:,None]>=0) and
                   np.all(candidate[:,:2]+h[:,None]<=target) and
                   container_length(candidate)<before-1e-9)
    except ValueError:
        pass
    if valid and save:
        updated,_,_=portfolio.add(n,candidate,'rotated_strip_v34')
    return {'n':n,'before_L':before,'target_L':target,
            'best_violation':float(result.fun),
            'feasible_improvement':valid,
            'parameters':result.x.tolist(),
            'portfolio_updated':updated,
            'elapsed_seconds':round(time.monotonic()-start,2)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--k',nargs='+',type=int,default=[3,4])
    p.add_argument('--maxiter',type=int,default=35)
    p.add_argument('--popsize',type=int,default=5)
    p.add_argument('--seed',type=int,default=34)
    p.add_argument('--save',action='store_true')
    a=p.parse_args()
    if a.maxiter<1 or a.popsize<2:
        p.error('maxiter>=1 and popsize>=2 required')
    for k in a.k:
        print(json.dumps(run(k,a.maxiter,a.popsize,a.seed,a.save)),flush=True)
    if not a.save:
        print('Dry run only; no portfolio updates or Kaggle submission.')


if __name__=='__main__':
    main()
