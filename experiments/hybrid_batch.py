import argparse
import csv
import json
from pathlib import Path
from src.hybrid import hybrid
from src.scoring import container_length, score
from src.packing import grid_packing


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--start', type=int, default=5)
    p.add_argument('--end', type=int, default=10)
    p.add_argument('--steps', type=int, default=5000)
    p.add_argument('--maxiter', type=int, default=120)
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 100, 200])
    args = p.parse_args()
    if not 1 <= args.start <= args.end <= 30:
        p.error('Require 1 <= start <= end <= 30')
    out = Path('outputs/hybrid')
    out.mkdir(parents=True, exist_ok=True)
    report = []
    for n in range(args.start, args.end+1):
        best, seed, log = hybrid(n, args.seeds, args.steps, args.maxiter)
        L = container_length(best)
        baseline_L = container_length(grid_packing(n))
        with (out/f'n{n}.csv').open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['square_id','x','y','angle'])
            for i, (x,y,t) in enumerate(best):
                w.writerow([i,format(x,'.17g'),format(y,'.17g'),format(t,'.17g')])
        (out/f'n{n}_runs.json').write_text(json.dumps(log,indent=2))
        record = {'n': n, 'best_seed': seed, 'baseline_L': baseline_L,
                  'best_L': L, 'baseline_score': score(n,baseline_L),
                  'best_score': score(n,L)}
        report.append(record)
        print(json.dumps(record), flush=True)
    with (out/'summary.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(report[0]))
        w.writeheader()
        w.writerows(report)
    print('Saved experiments to',out)
    print('These are per-puzzle experiments, not a full Kaggle submission.')

if __name__ == '__main__':
    main()
