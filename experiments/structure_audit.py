"""Compare geometric fingerprints, never copy reference coordinates."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def orientation_distance(angle):
    """Distance to nearest multiple of pi/2; square symmetry."""
    return abs((angle + math.pi / 4) % (math.pi / 2) - math.pi / 4)


def fingerprints(path):
    rows = defaultdict(list)
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        needed = {'n', 'x', 'y', 'angle'}
        if not needed.issubset(reader.fieldnames or []):
            raise ValueError('Expected columns n,x,y,angle')
        for row in reader:
            n = int(row['n'])
            x, y, t = float(row['x']), float(row['y']), float(row['angle'])
            if not all(map(math.isfinite, (x, y, t))):
                raise ValueError('Nonfinite coordinate')
            rows[n].append((x, y, t))
    output = {}
    for n, a in rows.items():
        if len(a) != n:
            raise ValueError(f'Puzzle {n}: expected {n} squares, got {len(a)}')
        xmin = min(x - (abs(math.cos(t)) + abs(math.sin(t))) / 2 for x, y, t in a)
        xmax = max(x + (abs(math.cos(t)) + abs(math.sin(t))) / 2 for x, y, t in a)
        ymin = min(y - (abs(math.cos(t)) + abs(math.sin(t))) / 2 for x, y, t in a)
        ymax = max(y + (abs(math.cos(t)) + abs(math.sin(t))) / 2 for x, y, t in a)
        L = max(xmax - xmin, ymax - ymin)
        rotated = [orientation_distance(t) > math.radians(2) for x, y, t in a]
        boundary = []
        for x, y, t in a:
            h = (abs(math.cos(t)) + abs(math.sin(t))) / 2
            boundary.append(min(x-h-xmin, xmax-x-h, y-h-ymin, ymax-y-h) < 0.6)
        rot_count = sum(rotated)
        output[n] = {'n': n, 'L': L, 'score': L / math.sqrt(n) - 1,
                     'rotated_fraction': rot_count / n,
                     'rotated_near_boundary_fraction':
                     sum(r and b for r, b in zip(rotated, boundary)) / max(rot_count, 1)}
    return output


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--local', default='outputs/submission_v6.csv')
    p.add_argument('--reference', default='outputs/reference/squares_222048_submission.csv')
    p.add_argument('--output', default='outputs/v23_structure_audit.csv')
    a = p.parse_args()
    local = fingerprints(a.local)
    reference = fingerprints(a.reference)
    records = []
    for n in range(1, 1001):
        if n not in local or n not in reference:
            continue
        l, r = local[n], reference[n]
        records.append({'n': n, 'local_score': l['score'],
                        'reference_score': r['score'],
                        'research_gap': l['score'] - r['score'],
                        'local_rotated_fraction': l['rotated_fraction'],
                        'reference_rotated_fraction': r['rotated_fraction'],
                        'reference_rotated_near_boundary_fraction':
                        r['rotated_near_boundary_fraction']})
    records.sort(key=lambda x: x['research_gap'], reverse=True)
    output = Path(a.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    print(json.dumps({'compared_puzzles': len(records),
                      'sum_research_gap': sum(x['research_gap'] for x in records),
                      'top_15': records[:15], 'output': str(output)}, indent=2))
    print('Research only: no reference coordinates copied or submitted.')


if __name__ == '__main__':
    main()
