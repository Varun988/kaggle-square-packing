import argparse
import csv
import json
from pathlib import Path
from src.optimizer import anneal
from src.scoring import score
from src.validator import validate_packing


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n', type=int, default=5)
    p.add_argument('--steps', type=int, default=12000)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    squares, stats = anneal(args.n, args.steps, args.seed)
    validate_packing(squares, tolerance=0.0)
    stats['baseline_score'] = score(args.n, stats['baseline_L'])
    stats['best_score'] = score(args.n, stats['best_L'])
    out = Path('outputs')
    out.mkdir(exist_ok=True)
    path = out / f'anneal_n{args.n}_seed{args.seed}.csv'
    with path.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['square_id','x','y','angle'])
        for i,(x,y,t) in enumerate(squares):
            w.writerow([i,format(x,'.17g'),format(y,'.17g'),format(t,'.17g')])
    print(json.dumps(stats, indent=2))
    print('Saved validated candidate:',path)
    print('Note: experiment CSV is NOT a full Kaggle submission.')

if __name__ == '__main__':
    main()
