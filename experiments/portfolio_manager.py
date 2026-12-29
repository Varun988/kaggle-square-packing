import argparse
import csv
from pathlib import Path
from src.portfolio import Portfolio, constructions
from src.scoring import container_length
from src.validator import validate_axis_aligned_grid


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--import-n5',action='store_true',help='Import earlier multistart winner')
    p.add_argument('--import-hybrid',action='store_true',help='Import n5..n10 hybrid results if present')
    p.add_argument('--report',action='store_true')
    args=p.parse_args()
    store=Portfolio()
    if args.import_n5:
        path=Path('outputs/multistart_n5/best.csv')
        if not path.exists():
            p.error(f'Missing {path}')
        print('n=5 previous winner:',store.import_file(5,path))
    if args.import_hybrid:
        for n in range(5,11):
            path=Path(f'outputs/hybrid/n{n}.csv')
            if path.exists():
                try:
                    print(f'n={n} hybrid:',store.import_file(n,path))
                except ValueError as e:
                    print(f'n={n} hybrid rejected:',e)
    # Demonstrate two constructive alternatives without claiming improvement.
    for name, a in constructions(10).items():
        validate_axis_aligned_grid(a)
        print(f'construction n=10 {name}: L={container_length(a):.6f}')
    if args.report or not (args.import_n5 or args.import_hybrid):
        total,top=store.report()
        print(f'Portfolio estimated total score: {total:.12f}')
        print('Top score-contributing puzzles (not necessarily easiest to improve):')
        for row in top:
            print(f"n={row['n']:4d} score={row['score']:.9f} optimized={row['optimized']}")

if __name__=='__main__':
    main()
