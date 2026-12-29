"""Run multiple simulated annealing seeds, retain the best valid solution.

Example: python -m experiments.multistart --n 5 --steps 12000 --seeds 42 100 200 300
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from src.optimizer import anneal
from src.packing import grid_packing
from src.scoring import container_length, score
from src.validator import validate_packing
from src.geometry import vertices


def strict_candidate_ok(squares, clearance=1e-8):
    """Require SAT clearance, not merely zero detected overlap.

    Uses negative tolerance to demand at least clearance along a separating
    axis for every pair. This is conservative and may reject edge contacts.
    """
    try:
        validate_packing(squares, tolerance=-clearance)
        return True
    except ValueError:
        return False


def save_plot(squares, path):
    a = np.asarray(squares)
    corners = np.stack([vertices(s) for s in a])
    low = corners.min(axis=(0, 1))
    high = corners.max(axis=(0, 1))
    L = float(max(high-low))
    fig, ax = plt.subplots(figsize=(6, 6))
    for i, quad in enumerate(corners):
        ax.add_patch(Polygon(quad, closed=True, facecolor=plt.cm.tab20(i % 20),
                             edgecolor='black', linewidth=1, alpha=.75))
        ax.text(a[i, 0], a[i, 1], str(i), ha='center', va='center', fontsize=9)
    ax.add_patch(Rectangle(low, L, L, fill=False, edgecolor='red', linewidth=2,
                           linestyle='--'))
    ax.set_xlim(low[0]-.2, low[0]+L+.2)
    ax.set_ylim(low[1]-.2, low[1]+L+.2)
    ax.set_aspect('equal')
    ax.set_title(f'n={len(a)} | L={L:.9f} | score={score(len(a), L):.9f}')
    ax.grid(alpha=.15)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=5)
    parser.add_argument('--steps', type=int, default=12000)
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 100, 200, 300])
    parser.add_argument('--clearance', type=float, default=1e-8)
    args = parser.parse_args()
    if not 1 <= args.n <= 30 or args.steps < 1 or not args.seeds:
        parser.error('Require 1 <= n <= 30, positive steps and at least one seed')
    if not 0 < args.clearance <= 1e-3:
        parser.error('Require 0 < clearance <= 1e-3')

    out = Path('outputs') / f'multistart_n{args.n}'
    out.mkdir(parents=True, exist_ok=True)
    best = grid_packing(args.n)
    best_L = container_length(best)
    best_seed = None
    rows = []
    for seed in args.seeds:
        candidate, stats = anneal(n=args.n, steps=args.steps, seed=seed)
        L = container_length(candidate)
        # Strict clearance is required for optimized candidates. A grid
        # baseline may touch, so it remains the guaranteed fallback.
        safe = strict_candidate_ok(candidate, args.clearance)
        improved = safe and L < best_L - 1e-9
        if improved:
            best = candidate.copy()
            best_L = L
            best_seed = seed
        rows.append({'seed': seed, 'L': L, 'score': score(args.n, L),
                     'strict_clearance_pass': safe,
                     'accepted_moves': stats['accepted'], 'new_best': improved})
        print(f'seed={seed} L={L:.9f} strict={safe} new_best={improved}', flush=True)

    # Revalidate final candidate with zero overlap tolerance.
    validate_packing(best, tolerance=0.0)
    with (out/'runs.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (out/'best.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['square_id', 'x', 'y', 'angle'])
        for i, (x, y, theta) in enumerate(best):
            writer.writerow([i, format(x, '.17g'), format(y, '.17g'), format(theta, '.17g')])
    save_plot(best, out/'best.png')
    summary = {'n': args.n, 'steps_per_seed': args.steps, 'seeds': args.seeds,
               'best_seed': best_seed, 'best_L': best_L,
               'best_score': score(args.n, best_L),
               'baseline_score': score(args.n, container_length(grid_packing(args.n))),
               'strict_clearance': args.clearance,
               'note': 'best_seed null means baseline was retained'}
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))
    print(f'Files: {out}/runs.csv, best.csv, best.png, summary.json')
    print('best.csv is a per-puzzle artifact, NOT a Kaggle submission.')

if __name__ == '__main__':
    main()
