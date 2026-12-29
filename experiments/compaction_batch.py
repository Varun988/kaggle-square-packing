import argparse
import csv
import json
from pathlib import Path
from src.compaction import compact
from src.portfolio import Portfolio
from src.scoring import container_length,score


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--start',type=int,default=6)
    p.add_argument('--end',type=int,default=12)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--seeds',nargs='+',type=int,default=[42,100,200])
    args=p.parse_args()
    if not 1<=args.start<=args.end<=30 or args.steps<1 or not args.seeds:
        p.error('Require 1<=start<=end<=30, positive steps and at least one seed')
    store=Portfolio()
    out=Path('outputs/compaction')
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for n in range(args.start,args.end+1):
        before=container_length(store.get(n))
        for seed in args.seeds:
            candidate,stats=compact(store.get(n),steps=args.steps,seed=seed)
            # The portfolio enforces clearance and accepts only improvement.
            try:
                accepted,old,new=store.add(n,candidate,source=f'compaction_seed{seed}')
            except ValueError:
                accepted=False
            after=container_length(store.get(n))
            row={'n':n,'seed':seed,'before_L':before,'candidate_L':stats['best_L'],
                 'portfolio_L':after,'score':score(n,after),
                 'accepted':accepted,'seconds':round(stats['elapsed_seconds'],3),
                 'moves_accepted':stats['accepted_improvements']}
            rows.append(row)
            print(json.dumps(row),flush=True)
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    total,_=store.report(top=1)
    print(f'Portfolio estimated score: {total:.12f}')
    print('Saved:',out/'summary.csv')
    print('No Kaggle submission generated or uploaded.')

if __name__=='__main__':
    main()
