import argparse
import csv
import json
import math
from pathlib import Path
from src.warmstart import search
from src.portfolio import Portfolio
from src.scoring import container_length, score

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--start', type=int, default=6)
    p.add_argument('--end', type=int, default=12)
    p.add_argument('--steps', type=int, default=2000)
    p.add_argument('--seeds', type=int, nargs='+', default=[42,100,200])
    args = p.parse_args()
    if not 1 <= args.start <= args.end <= 30 or args.steps < 1 or not args.seeds:
        p.error('Require 1<=start<=end<=30, positive steps and seeds')
    store = Portfolio()
    out = Path('outputs/warmstart')
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in range(args.start,args.end+1):
        if math.isqrt(n)**2 == n:
            print(json.dumps({'n':n,'skipped':'perfect square'}),flush=True)
            continue
        for seed in args.seeds:
            before = container_length(store.get(n))
            candidate, stats = search(store.get(n), steps=args.steps, seed=seed)
            try:
                accepted, _, _ = store.add(
                    n, candidate, source=f'warmstart_v11_seed{seed}'
                )
            except ValueError:
                accepted = False
            after = container_length(store.get(n))
            row = {'n':n,'seed':seed,'before_L':before,'candidate_L':stats['best_L'],
                   'portfolio_L':after,'accepted':accepted,'score':score(n,after),
                   'moves_accepted':stats['accepted_moves'],
                   'valid_improvements':stats['valid_improvements'],
                   'invalid_candidates':stats['invalid_candidates'],
                   'seconds':stats['seconds']}
            rows.append(row)
            print(json.dumps(row),flush=True)
    if rows:
        with (out/'summary.csv').open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    total,_ = store.report(top=1)
    print(f'Portfolio estimated score: {total:.12f}')
    print('No Kaggle submission generated or uploaded.')
if __name__ == '__main__':
    main()
