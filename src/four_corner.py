"""Four k-by-k corner grids and one central 45-degree unit square.
A classic geometric construction, implemented from its defining formula.
For n=4*k*k+1, enclosing side is 2*k+1/sqrt(2) before clearance.
"""
import math
import numpy as np
from .scoring import container_length
from .validator import validate_packing

def construct(k, dilation=1e-7):
    if not isinstance(k,(int,np.integer)) or k<1 or 4*k*k+1>1000:
        raise ValueError('Require integer k>=1 with 4*k*k+1<=1000')
    if not 0<dilation<=1e-3:
        raise ValueError('Require positive dilation <= 1e-3')
    L=2*k+1/math.sqrt(2)
    rows=[]
    # Four disjoint k x k blocks touching the four outer corners.
    for left in (0.0,L-k):
        for bottom in (0.0,L-k):
            for iy in range(k):
                for ix in range(k):
                    rows.append((left+ix+.5,bottom+iy+.5,0.0))
    rows.append((L/2,L/2,math.pi/4))
    a=np.asarray(rows,dtype=float)
    # Expand center-to-center distances to turn exact contacts into gaps.
    a[:,:2]*=1+dilation
    return a

def target_counts():
    return [4*k*k+1 for k in range(1,math.isqrt(999//4)+1)]
