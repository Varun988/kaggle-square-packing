"""Compete independent search strategies; save only strict portfolio improvements."""
import argparse
import csv
import json
import math
import time
from pathlib import Path
from src.portfolio import Portfolio
from src.scoring import container_length, score
from src.validator import validate_packing
from src.optimizer import anneal
from src.hybrid import refine
from src.constructions import search as construction_search

def valid(a, clearance=1e-8):
    try:
        validate_packing(a,tolerance=-clearance)
        return True
    except ValueError:
        return False

def consider(store,n,candidate,source):
    old=container_length(store.get(n))
    L=container_length(candidate)
    if L>=old-1e-9 or not valid(candidate):
        return False
    accepted,_,_=store.add(n,candidate,source=source)
    return bool(accepted)

def run_one(store,n,strategies,seeds,steps,maxiter,angles):
    rows=[]
    def record(method,seed,candidate,elapsed,detail=''):
        before=container_length(store.get(n))
        L=container_length(candidate)
        safe=valid(candidate)
        accepted=consider(store,n,candidate,f'v13_{method}_seed{seed}')
        after=container_length(store.get(n))
        row={'n':n,'method':method,'seed':seed,'before_L':before,
             'candidate_L':L,'strict_valid':safe,'accepted':accepted,
             'portfolio_L':after,'score':score(n,after),
             'seconds':round(elapsed,3),'detail':str(detail)}
        rows.append(row)
        print(json.dumps(row),flush=True)
    if 'construction' in strategies:
        t=time.perf_counter()
        candidates=construction_search(n,angles=angles,limit=5)
        for rank,(L,desc,a) in enumerate(candidates):
            record('construction',rank,a,time.perf_counter()-t,desc)
    if 'anneal' in strategies:
        for seed in seeds:
            t=time.perf_counter()
            a,stats=anneal(n=n,steps=steps,seed=seed)
            record('anneal',seed,a,time.perf_counter()-t,
                   'accepted_moves='+str(stats['accepted']))
            if 'refine' in strategies and valid(a):
                t=time.perf_counter()
                b=refine(a,maxiter=maxiter)
                record('refine_anneal',seed,b,time.perf_counter()-t)
    if 'refine' in strategies:
        t=time.perf_counter()
        a=refine(store.get(n),maxiter=maxiter)
        record('refine_portfolio',-1,a,time.perf_counter()-t)
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--start',type=int,default=6)
    p.add_argument('--end',type=int,default=12)
    p.add_argument('--steps',type=int,default=12000)
    p.add_argument('--maxiter',type=int,default=30)
    p.add_argument('--angles',type=int,default=7)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,100])
    p.add_argument('--strategies',nargs='+',choices=['construction','anneal','refine'],
                   default=['construction','anneal','refine'])
    args=p.parse_args()
    if not 1<=args.start<=args.end<=30 or args.steps<1 or args.maxiter<1 or args.angles<2 or not args.seeds:
        p.error('Require n 1..30, positive steps/iterations, angles>=2 and seeds')
    store=Portfolio()
    out=Path('outputs/multi_strategy')
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for n in range(args.start,args.end+1):
        if math.isqrt(n)**2==n:
            print(json.dumps({'n':n,'skipped':'perfect square'}),flush=True)
            continue
        rows.extend(run_one(store,n,args.strategies,args.seeds,args.steps,args.maxiter,args.angles))
    if rows:
        with (out/'summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader();w.writerows(rows)
    total,_=store.report(top=1)
    print(f'Portfolio estimated score: {total:.12f}')
    print('Saved:',out/'summary.csv')
    print('No Kaggle submission generated or uploaded.')
if __name__=='__main__':
    main()
