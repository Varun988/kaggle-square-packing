import argparse
import csv
import json
import math
from pathlib import Path
from src.constrained_refine import refine
from src.portfolio import Portfolio
from src.scoring import container_length,score

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--start',type=int,default=6)
    p.add_argument('--end',type=int,default=12)
    p.add_argument('--maxiter',type=int,default=30)
    p.add_argument('--restarts',type=int,default=2)
    p.add_argument('--seeds',type=int,nargs='+',default=[42])
    args=p.parse_args()
    if not 1<=args.start<=args.end<=30 or args.maxiter<1 or args.restarts<1 or not args.seeds:
        p.error('Require n 1..30, positive iterations/restarts and seeds')
    store=Portfolio()
    out=Path('outputs/constrained')
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for n in range(args.start,args.end+1):
        if math.isqrt(n)**2==n:
            print(json.dumps({'n':n,'skipped':'perfect square'}),flush=True)
            continue
        for seed in args.seeds:
            before=container_length(store.get(n))
            candidate,stats=refine(store.get(n),seed=seed,maxiter=args.maxiter,
                                   restarts=args.restarts)
            accepted=False
            if stats['best_L']<before-1e-9:
                accepted,_,_=store.add(n,candidate,source=f'constrained_v12_seed{seed}')
            after=container_length(store.get(n))
            row={'n':n,'seed':seed,'before_L':before,'candidate_L':stats['best_L'],
                 'portfolio_L':after,'accepted':accepted,'score':score(n,after),
                 'attempts':stats['attempts'],'valid_candidates':stats['valid_candidates'],
                 'improvements':stats['improvements'],'seconds':stats['seconds']}
            rows.append(row)
            print(json.dumps(row),flush=True)
    if rows:
        with (out/'summary.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)
    total,_=store.report(top=1)
    print(f'Portfolio estimated score: {total:.12f}')
    print('No Kaggle submission generated or uploaded.')
if __name__=='__main__':
    main()
