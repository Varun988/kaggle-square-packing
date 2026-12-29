"""Search rotated polyomino row layouts with exact nonoverlap geometry."""
import argparse
import json
import math
import numpy as np
from src.portfolio import Portfolio
from src.scoring import container_length
from src.validator import validate_packing


def partitions(n, max_width, max_rows, max_shapes):
    """Enumerate bounded nonincreasing row lengths."""
    produced = 0
    def visit(left, upper, rows):
        nonlocal produced
        if produced >= max_shapes:
            return
        if left == 0:
            produced += 1
            yield tuple(rows)
            return
        if len(rows) >= max_rows:
            return
        for width in range(min(left, upper), 0, -1):
            yield from visit(left - width, width, rows + [width])
    yield from visit(n, max_width, [])


def layout(lengths, alignment):
    centers = []
    width = max(lengths)
    for row, count in enumerate(lengths):
        offset = {'left': 0., 'center': (width - count) / 2.,
                  'right': float(width - count)}[alignment]
        for col in range(count):
            centers.append((col + 0.5 + offset, row + 0.5, 0.))
    return np.asarray(centers, dtype=float)


def rotate(a, angle):
    c, s = math.cos(angle), math.sin(angle)
    result = a.copy()
    result[:, 0] = c * a[:, 0] - s * a[:, 1]
    result[:, 1] = s * a[:, 0] + c * a[:, 1]
    result[:, 2] = angle
    return result


def search(n, max_shapes=1500, angles=91, save=False):
    if not 2 <= n <= 100:
        raise ValueError('Pilot supports 2 <= n <= 100')
    portfolio = Portfolio()
    old_L = container_length(portfolio.get(n))
    best_L = old_L
    best = None
    best_details = None
    count = 0
    width = math.ceil(math.sqrt(n)) + 3
    for rows in partitions(n, width, width + 2, max_shapes):
        for alignment in ('left', 'center', 'right'):
            base = layout(rows, alignment)
            for theta in np.linspace(-math.pi / 4, math.pi / 4, angles):
                count += 1
                candidate = rotate(base, float(theta))
                # Dilation guarantees strict clearance between originally touching cells.
                candidate[:, :2] *= 1.0000001
                L = container_length(candidate)
                if L < best_L - 1e-9:
                    validate_packing(candidate, tolerance=-1e-8)
                    best_L = L
                    best = candidate
                    best_details = {'rows': rows, 'alignment': alignment,
                                    'angle': float(theta)}
    updated = False
    if save and best is not None:
        updated, _, _ = portfolio.add(n, best, source='rotated_staircase_v20')
    return {'n': n, 'initial_L': old_L, 'candidate_L': best_L,
            'score_gain': (old_L - best_L) / math.sqrt(n),
            'evaluated': count, 'best_structure': best_details,
            'portfolio_updated': updated}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--puzzles', nargs='+', type=int, default=[6, 7, 11, 12, 18, 19])
    p.add_argument('--max-shapes', type=int, default=1500)
    p.add_argument('--angles', type=int, default=91)
    p.add_argument('--save', action='store_true')
    args = p.parse_args()
    if args.max_shapes < 1 or args.angles < 2:
        p.error('max-shapes >= 1 and angles >= 2 required')
    for n in args.puzzles:
        print(json.dumps(search(n, args.max_shapes, args.angles, args.save)), flush=True)
    if not args.save:
        print('Dry run only; portfolio unchanged. No Kaggle submission.')


if __name__ == '__main__':
    main()
