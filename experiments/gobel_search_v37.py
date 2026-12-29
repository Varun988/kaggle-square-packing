"""Experimental read-only 45-degree strip packing search (not a proven Goebel implementation).
Source idea: Friedman (2009), Section 2, diagonal strip. No imported coordinates.
"""
import argparse, json, math
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix

D=1/math.sqrt(2)

def vertices(s):
    x,y,t=s; c=math.cos(t); z=math.sin(t)
    return [(x+u*c-v*z,y+u*z+v*c) for u,v in ((-.5,-.5),(-.5,.5),(.5,.5),(.5,-.5))]

def overlap(a,b,tol=1e-9):
    A=vertices(a);B=vertices(b)
    for polygon in (A,B):
        for i in range(4):
            dx=polygon[(i+1)%4][0]-polygon[i][0];dy=polygon[(i+1)%4][1]-polygon[i][1]
            ax,ay=-dy,dx
            p=[x*ax+y*ay for x,y in A];q=[x*ax+y*ay for x,y in B]
            if max(p)<=min(q)+tol or max(q)<=min(p)+tol:return False
    return True

def inside(s,L,tol=1e-9):
    return all(-tol<=x<=L+tol and -tol<=y<=L+tol for x,y in vertices(s))

def search(a, shifts=7, time_limit=8):
    n=a*a+a+3+math.floor((a-1)*math.sqrt(2)); L=a+1+D
    b=1+math.floor((a-1)*math.sqrt(2)); need=n-b
    # Diamond centers form a contiguous diagonal strip, with a tunable slide.
    base=(L-(b-1)*D)/2
    best={'n':n,'L_bound':L,'required_axis':need,'diamonds':b,'best_axis':0,'feasible':False}
    for delta in np.linspace(-min(.3,base-D),min(.3,base-D),shifts):
        strip=[(base+delta+(k-(b-1)/2)*D,base-delta-(k-(b-1)/2)*D,math.pi/4) for k in range(b)]
        if any(not inside(s,L) for s in strip) or any(overlap(s,t) for i,s in enumerate(strip) for t in strip[i+1:]):continue
        candidates=[]
        # Two corner-anchored integer lattices, plus cross-anchored lattices.
        anchors=[.5,L-.5-a]
        for x0 in anchors:
            for y0 in anchors:
                for i in range(a+1):
                    for j in range(a+1):
                        s=(x0+i,y0+j,0.)
                        if inside(s,L) and all(not overlap(s,t) for t in strip) and not any(abs(s[0]-v[0])<1e-8 and abs(s[1]-v[1])<1e-8 for v in candidates):candidates.append(s)
        m=len(candidates)
        if m<need:continue
        edges=[(i,j) for i in range(m) for j in range(i+1,m) if overlap(candidates[i],candidates[j])]
        mat=lil_matrix((len(edges),m),dtype=float)
        for k,(i,j) in enumerate(edges):mat[k,i]=1;mat[k,j]=1
        constraints=LinearConstraint(mat.tocsr(),-np.inf,np.ones(len(edges))) if edges else None
        result=milp(-np.ones(m),integrality=np.ones(m),bounds=Bounds(np.zeros(m),np.ones(m)),constraints=constraints,options={'time_limit':time_limit})
        if result.x is None:continue
        chosen=[candidates[i] for i,x in enumerate(result.x) if x>.5]
        if len(chosen)>best['best_axis']:best.update(best_axis=len(chosen),delta=float(delta))
        if len(chosen)>=need:
            packing=strip+chosen[:need]
            if len(packing)==n and all(inside(s,L) for s in packing) and not any(overlap(s,t) for i,s in enumerate(packing) for t in packing[i+1:]):
                best.update(feasible=True,packing=packing,best_axis=need)
                return best
    return best

def main():
    p=argparse.ArgumentParser();p.add_argument('--a',type=int,default=4);p.add_argument('--shifts',type=int,default=7);p.add_argument('--time-limit',type=float,default=8);p.add_argument('--output',default='')
    args=p.parse_args()
    if not 1<=args.a<=10 or not 1<=args.shifts<=100 or not 0.1<=args.time_limit<=120:p.error('a=1..10, shifts=1..100, time-limit=0.1..120')
    r=search(args.a,args.shifts,args.time_limit)
    if args.output and r['feasible']:
        import csv
        from pathlib import Path
        path=Path(args.output)
        if path.exists():p.error('Refusing to overwrite output')
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['n','square_id','x','y','angle'])
            for i,(x,y,t) in enumerate(r['packing']):w.writerow([r['n'],i,format(x,'.17g'),format(y,'.17g'),format(t,'.17g')])
        print('EXPERIMENTAL CANDIDATE:',path,'Verify with repository SAT validator before any portfolio use.')
    r.pop('packing',None)
    print(json.dumps(r))
    print('Read-only experiment. Feasible=False means no result, not impossibility.')
if __name__=='__main__':main()
