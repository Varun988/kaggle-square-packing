import math
import time
import numpy as np
from .optimizer import _energy
from .scoring import container_length
from .validator import validate_packing

def safe(a, clearance=1e-8):
    try:
        validate_packing(a, tolerance=-clearance)
        return True
    except ValueError:
        return False

def search(start, steps=2000, seed=42, clearance=1e-8, penalty=30.0):
    a = np.asarray(start, dtype=float)
    if a.ndim != 2 or a.shape[1] != 3 or not len(a) or not np.isfinite(a).all():
        raise ValueError('Expected finite nonempty (n,3) placement')
    if steps < 1 or not 0 < clearance <= 1e-3 or penalty <= 0:
        raise ValueError('Invalid parameters')
    if not safe(a, 0):
        raise ValueError('Starting placement overlaps')
    rng = np.random.default_rng(seed)
    current, best = a.copy(), a.copy()
    energy = _energy(current, penalty)
    best_L = container_length(best)
    accepted = improved = rejected = 0
    started = time.perf_counter()
    n = len(a)
    for k in range(steps):
        frac = k / max(steps-1, 1)
        temperature = .35 * (.003/.35)**frac
        trial = current.copy()
        mode = int(rng.integers(4))
        if mode in (0, 3) or n == 1:
            ids = np.array([rng.integers(n)])
        elif mode == 1:
            ids = rng.choice(n, size=int(rng.integers(2, min(n, 5)+1)), replace=False)
        else:
            axis = int(rng.integers(2))
            cutoff = np.quantile(current[:,axis], rng.choice([.25,.75]))
            ids = np.flatnonzero(current[:,axis] <= cutoff if rng.random()<.5 else current[:,axis]>=cutoff)
        scale = (.28 if rng.random()<.85 else .65) * .2**frac
        trial[ids,:2] += rng.normal(0, scale, size=2)
        if mode in (0,3) and rng.random()<.55:
            trial[ids,2] += rng.normal(0, .2 * .3**frac, size=len(ids))
        new_energy = _energy(trial, penalty)
        delta = new_energy-energy
        if delta <= 0 or rng.random() < math.exp(-min(delta/temperature,700)):
            current, energy = trial, new_energy
            accepted += 1
            L = container_length(current)
            if L < best_L - 1e-9:
                if safe(current, clearance):
                    best, best_L = current.copy(), L
                    improved += 1
                else:
                    rejected += 1
    return best, {'seed':seed, 'steps':steps, 'accepted_moves':accepted,
                  'valid_improvements':improved, 'invalid_candidates':rejected,
                  'initial_L':container_length(a), 'best_L':best_L,
                  'seconds':round(time.perf_counter()-started,3)}
