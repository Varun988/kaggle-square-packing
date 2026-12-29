import math
import numpy as np
from .packing import grid_packing
from .scoring import container_length
from .validator import validate_packing


def _energy(a, penalty=15.0):
    """Container length plus smooth-ish SAT overlap penalty.

    SAT penetration = minimum overlap along the four square edge normals.
    Penalizing penetration squared helps the search cross invalid states.
    """
    x, y, t = a.T
    h = (np.abs(np.cos(t)) + np.abs(np.sin(t))) * .5
    length = max(np.max(x+h)-np.min(x-h), np.max(y+h)-np.min(y-h))
    c, s = np.cos(t), np.sin(t)
    u = np.column_stack((c,s))
    v = np.column_stack((-s,c))
    cost = 0.0
    for i in range(len(a)):
        for j in range(i+1,len(a)):
            d = a[j,:2]-a[i,:2]
            # Broad-phase check; axis-aligned bounding boxes cannot overlap.
            if abs(d[0]) >= h[i]+h[j] or abs(d[1]) >= h[i]+h[j]:
                continue
            depths = []
            for axis in (u[i],v[i],u[j],v[j]):
                ri = .5*(abs(axis@u[i])+abs(axis@v[i]))
                rj = .5*(abs(axis@u[j])+abs(axis@v[j]))
                depths.append(ri+rj-abs(axis@d))
            depth = min(depths)
            if depth > 0:
                cost += depth*depth
    return float(length + penalty*cost)


def anneal(n=5, steps=12000, seed=42, penalty=15.0):
    """Explore placements; only return strictly validated improvements.

    Starts from a valid grid. Reproducible given seed. Does not guarantee
    improvement or optimality. Uses O(n^2) pair checks per proposal.
    """
    if not 1 <= n <= 30:
        raise ValueError('This teaching experiment supports n=1..30')
    if steps < 1:
        raise ValueError('steps must be positive')
    rng = np.random.default_rng(seed)
    baseline = grid_packing(n)
    best = baseline.copy()
    best_length = container_length(best)
    current = baseline.copy()
    energy = _energy(current, penalty)
    accepted = 0
    for k in range(steps):
        frac = k / max(steps-1, 1)
        temp = .35 * (.003/.35)**frac
        proposal = current.copy()
        i = rng.integers(n)
        # Occasionally make large moves to escape grid topology.
        scale = .55 if rng.random() < .15 else .16
        proposal[i,:2] += rng.normal(0, scale, size=2)
        if rng.random() < .35:
            proposal[i,2] += rng.normal(0, .28)
        new_energy = _energy(proposal, penalty)
        delta = new_energy-energy
        if delta <= 0 or rng.random() < math.exp(-delta/temp):
            current, energy = proposal, new_energy
            accepted += 1
            length = container_length(current)
            if length < best_length - 1e-8:
                try:
                    # Reject any candidate with overlap, even if its penalty is low.
                    validate_packing(current, tolerance=0.0)
                except ValueError:
                    pass
                else:
                    best = current.copy()
                    best_length = length
    return best, {'baseline_L': container_length(baseline),
                  'best_L': best_length, 'accepted': accepted,
                  'steps': steps, 'seed': seed}
