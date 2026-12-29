"""Independently implemented L-extension of a four-corner five-square seed.
Build n=p*p+1 for p=2..31, L=p+1/sqrt(2), plus numerical clearance.
"""
import math
import numpy as np

def construct(p, dilation=1e-7):
    if not isinstance(p,(int,np.integer)) or not 2<=p<=31:
        raise ValueError('Require integer p in 2..31')
    if not 0<dilation<=1e-3:
        raise ValueError('Require positive dilation <= 1e-3')
    L=2+1/math.sqrt(2)
    rows=[]
    for left in (0,L-1):
        for bottom in (0,L-1):
            rows.append((left+.5,bottom+.5,0.0))
    rows.append((L/2,L/2,math.pi/4))
    # A layer extends the square container by one. The right and top strips
    # contain p squares each, plus one in the newly created top-right corner.
    for width in range(2,p):
        for i in range(width):
            rows.append((L+.5,i+.5,0.0))
            rows.append((i+.5,L+.5,0.0))
        rows.append((L+.5,L+.5,0.0))
        L+=1
    a=np.asarray(rows,dtype=float)
    a[:,:2]*=1+dilation
    return a

def counts():
    return [p*p+1 for p in range(2,32)]
