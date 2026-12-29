"""Penalty continuation for small rotated-square packing instances.
Optimization may traverse overlapping states; output never regresses or overlaps.
"""
import time
import numpy as np
from scipy.optimize import minimize
from .scoring import container_length
from .validator import validate_packing

def dimensions(a):
    h=(np.abs(np.cos(a[:,2]))+np.abs(np.sin(a[:,2])))/2
    return (float(np.max(a[:,0]+h)-np.min(a[:,0]-h)),
            float(np.max(a[:,1]+h)-np.min(a[:,1]-h)))

def overlap_penalty(a):
    # SAT penetration depth squared, vectorized over pairs.
    n=len(a)
    if n<2:
        return 0.0
    i,j=np.triu_indices(n,1)
    t=a[:,2]
    c,s=np.cos(t),np.sin(t)
    u=np.stack((c,s),axis=1)
    v=np.stack((-s,c),axis=1)
    h=(np.abs(c)+np.abs(s))/2
    d=a[j,:2]-a[i,:2]
    near=(np.abs(d[:,0])<h[i]+h[j]) & (np.abs(d[:,1])<h[i]+h[j])
    if not np.any(near):
        return 0.0
    i,j,d=i[near],j[near],d[near]
    axes=np.stack((u[i],v[i],u[j],v[j]),axis=1)
    # axes shape (pairs,4,2); square radii on each candidate axis.
    ri=.5*(np.abs(np.sum(axes*u[i,None,:],axis=2))+
           np.abs(np.sum(axes*v[i,None,:],axis=2)))
    rj=.5*(np.abs(np.sum(axes*u[j,None,:],axis=2))+
           np.abs(np.sum(axes*v[j,None,:],axis=2)))
    depth=np.min(ri+rj-np.abs(np.sum(axes*d[:,None,:],axis=2)),axis=1)
    return float(np.sum(np.maximum(depth,0)**2))

def energy(a, weight=100.0, secondary=.02):
    w,h=dimensions(a)
    return max(w,h)+secondary*(w+h)+weight*overlap_penalty(a)

def safe(a, clearance=1e-8):
    try:
        validate_packing(a,tolerance=-clearance)
        return True
    except ValueError:
        return False

def refine(start, seed=42, maxiter=50, restarts=2, clearance=1e-8):
    a=np.asarray(start,dtype=float)
    if a.ndim!=2 or a.shape[1]!=3 or len(a)<1 or not np.isfinite(a).all():
        raise ValueError('Expected finite nonempty (n,3) placement')
    if len(a)>30 or maxiter<1 or restarts<1 or not 0<clearance<=1e-3:
        raise ValueError('Require n<=30, positive iterations/restarts and clearance')
    if not safe(a,0):
        raise ValueError('Starting placement overlaps')
    rng=np.random.default_rng(seed)
    best=a.copy()
    best_L=container_length(best)
    attempts=valid_candidates=improvements=0
    started=time.perf_counter()
    n=len(a)
    for restart in range(restarts):
        # Include an exact warm start, then independent perturbed starts.
        initial=best.copy()
        if restart:
            initial[:,:2]+=rng.normal(0,.12,size=(n,2))
            initial[:,2]+=rng.normal(0,.08,size=n)
        current=initial
        # Penalty continuation: progressively discourage collisions.
        for weight in (20.0,100.0,500.0):
            x0=current.ravel()
            bounds=[]
            for k in range(n):
                bounds.extend(((a[k,0]-1.5,a[k,0]+1.5),
                               (a[k,1]-1.5,a[k,1]+1.5),
                               (a[k,2]-.9,a[k,2]+.9)))
            result=minimize(lambda z: energy(z.reshape(n,3),weight),x0,
                            method='Powell',bounds=bounds,
                            options={'maxiter':maxiter,'xtol':1e-4,'ftol':1e-6})
            current=result.x.reshape(n,3)
            attempts+=1
            if safe(current,clearance):
                valid_candidates+=1
                L=container_length(current)
                if L<best_L-1e-9:
                    best,best_L=current.copy(),L
                    improvements+=1
    return best,{'seed':seed,'initial_L':container_length(a),'best_L':best_L,
                 'attempts':attempts,'valid_candidates':valid_candidates,
                 'improvements':improvements,'seconds':round(time.perf_counter()-started,3)}
