"""Constructive unit-square lattice candidates with varied orientation/shape.

The square centers form a rotated orthogonal lattice with pitch > 1, so
adjacent squares have a small geometric clearance. This search is heuristic;
no improvement over a grid is guaranteed.
"""
import math
import numpy as np
from .scoring import container_length
from .validator import validate_packing


def lattice(n, rows, cols, angle, selection='row', pitch=1.000001):
    if rows*cols < n or n < 1 or pitch <= 1:
        raise ValueError('Require capacity >= n and pitch > 1')
    ij=np.array([(r,c) for r in range(rows) for c in range(cols)],dtype=float)
    if selection == 'row':
        chosen=ij[:n]
    elif selection == 'center':
        midpoint=np.array([(rows-1)/2,(cols-1)/2])
        order=np.argsort(np.sum((ij-midpoint)**2,axis=1),kind='stable')
        chosen=ij[order[:n]]
    elif selection == 'edge':
        # Trim from one corner of an otherwise filled rectangle.
        chosen=ij[-n:]
    else:
        raise ValueError('Unknown selection')
    # Original grid centers are (column, row). Rotate entire lattice.
    centers=np.column_stack((chosen[:,1],chosen[:,0]))*pitch
    c,s=math.cos(angle),math.sin(angle)
    rotation=np.array([[c,-s],[s,c]])
    centers=centers@rotation.T
    a=np.column_stack((centers,np.full(n,angle)))
    return a


def candidates(n, angles=13):
    """Yield unique heuristic candidates for n <= 30."""
    if not 1 <= n <= 30 or angles < 2:
        raise ValueError('Require n in 1..30 and angles >= 2')
    seen=set()
    max_side=math.ceil(math.sqrt(n))+2
    for rows in range(1,max_side+1):
        for cols in range(1,max_side+1):
            if rows*cols < n or rows*cols > n+max_side:
                continue
            for angle in np.linspace(0,math.pi/4,angles):
                for selection in ('row','center','edge'):
                    key=(rows,cols,round(float(angle),10),selection)
                    if key in seen:
                        continue
                    seen.add(key)
                    yield key,lattice(n,rows,cols,float(angle),selection)


def search(n,angles=13,limit=12):
    """Rank valid constructions by container length; return best few."""
    best=[]
    for desc,a in candidates(n,angles):
        # Small n only; exact SAT validation before ranking.
        validate_packing(a,tolerance=-1e-8)
        best.append((container_length(a),desc,a))
    best.sort(key=lambda item:item[0])
    return best[:limit]
