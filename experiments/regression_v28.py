"""Check known valid packings and the v27 geometric model independently."""
import json
import math
import numpy as np
from src.portfolio import Portfolio
from src.scoring import container_length
from src.validator import validate_packing
from experiments.block_discovery_batch import layout, collision_energy


def five_square_control():
    L = 2 + 1 / math.sqrt(2)
    a = layout(((1,1),)*4, L, L/2, L/2, math.pi/4)
    a[:, :2] *= 1.0000001
    validate_packing(a, tolerance=-1e-8)
    return a


def run():
    p = Portfolio()
    control = five_square_control()
    result = {'five_square_control_L': container_length(control),
              'five_square_control_collision_energy': collision_energy(control),
              'known_packings': []}
    for n in (5, 10, 17, 26):
        a = p.get(n)
        validate_packing(a, tolerance=-1e-8)
        L = container_length(a)
        expected = math.isqrt(n-1) + 1 / math.sqrt(2)
        result['known_packings'].append({'n': n, 'L': L,
             'theoretical_L': expected, 'difference': L - expected,
             'score': L/math.sqrt(n)-1})
    print(json.dumps(result, indent=2))
    print('Read-only regression: no portfolio updates or Kaggle submission.')


if __name__ == '__main__':
    run()
