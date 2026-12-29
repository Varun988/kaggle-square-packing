import argparse
import csv
from pathlib import Path
from src.packing import grid_packing
from src.scoring import container_length, score
from src.validator import validate_axis_aligned_grid

def main():
    parser = argparse.ArgumentParser(description='Generate Kaggle grid baseline')
    parser.add_argument('--max-n', type=int, default=1000)
    parser.add_argument('--output', default='outputs/submission.csv')
    args = parser.parse_args()
    if not 1 <= args.max_n <= 1000:
        parser.error('--max-n must be between 1 and 1000')
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    total = 0.0
    row_id = 0
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['id', 'n', 'square_id', 'x', 'y', 'angle'])
        for n in range(1, args.max_n + 1):
            squares = grid_packing(n)
            validate_axis_aligned_grid(squares)
            total += score(n, container_length(squares))
            for square_id, (x, y, angle) in enumerate(squares):
                writer.writerow([row_id, n, square_id, format(x, '.15g'),
                                 format(y, '.15g'), format(angle, '.15g')])
                row_id += 1
    print(f'Generated {row_id:,} rows for n=1..{args.max_n}')
    print(f'Baseline score: {total:.12f}')
    print(f'CSV: {path.resolve()}')

if __name__ == '__main__':
    main()
