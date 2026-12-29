"""Independent coordinate construction of Goebel diagonal-strip packings.
Mathematical reference: Erich Friedman, Packing Unit Squares in Squares (2009), Section 2.
https://erich-friedman.github.io/papers/squares/squares.html

Dry-run by default. Does not modify portfolio or Kaggle submissions.
"""
import argparse, csv, json, math
import numpy as np
from src.validator import validate_packing
from src.scoring import container_length
from src.portfolio import Portfolio

D=1/math.sqrt(2)

def construct(a, clearance=2e-7):
    if not isinstance(a,int) or not 1<=a<=30:raise ValueError('a must be 1..30')
    if not 0<=clearance<=1e-4:raise ValueError('clearance must be 0..1e-4')
    L=a+1+D
    b=1+math.floor((a-1)*math.sqrt(2))
    squares=[]
    # Two opposite triangular staircases, each containing a(a+1)/2 squares.
    for i in range(a):
        for j in range(a-i):
            squares.append((i+.5,j+.5,0.))
            squares.append((L-i-.5,L-j-.5,0.))
    # Two free corner squares on opposite ends of the diagonal strip.
    squares.extend(((.5,L-.5,0.),(L-.5,.5,0.)))
    # Central diagonal strip: b diamonds, separated by sqrt(2)/2 along each axis.
    for k in range(b):
        offset=(k-(b-1)/2)*D
        squares.append((L/2+offset,L/2-offset,math.pi/4))
    expected=a*a+a+3+math.floor((a-1)*math.sqrt(2))
    if len(squares)!=expected:raise AssertionError('Construction count mismatch')
    arr=np.asarray(squares,dtype=float)
    # Uniform expansion of CENTER coordinates provides a SAT clearance margin.
    # Unit-square side lengths and angles remain unchanged.
    if clearance:
        arr[:,:2]=(arr[:,:2]-L/2)*(1+clearance)+L/2
        arr[:,:2]+=clearance*L  # keep all corners inside nonnegative coordinates
    return expected,arr

def evaluate(a,clearance=2e-7):
    n,arr=construct(a,clearance)
    validate_packing(arr,tolerance=-1e-8)
    h=(np.abs(np.cos(arr[:,2]))+np.abs(np.sin(arr[:,2])))/2
    if not np.all(arr[:,:2]-h[:,None]>=-1e-9):raise ValueError('Negative boundary')
    L=container_length(arr)
    before=container_length(Portfolio().get(n))
    return {'a':a,'n':n,'before_L':float(before),'candidate_L':float(L),
            'score_gain':float(max(0,(before-L)/math.sqrt(n))),
            'feasible':True,'portfolio_updated':False},arr

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--a',type=int,nargs='+',default=[4,5,6])
    p.add_argument('--clearance',type=float,default=2e-7)
    p.add_argument('--export',default='',help='Optional research-only CSV, not a Kaggle submission')
    args=p.parse_args()
    if len(set(args.a))!=len(args.a):p.error('duplicate a values')
    all_rows=[];results=[]
    for a in args.a:
        result,arr=evaluate(a,args.clearance)
        results.append(result)
        print(json.dumps(result),flush=True)
        for i,(x,y,t) in enumerate(arr):all_rows.append((result['n'],i,format(x,'.17g'),format(y,'.17g'),format(t,'.17g')))
    print(json.dumps({'potential_total_gain':sum(r['score_gain'] for r in results),'note':'Research-only, independent geometric constructions, validated locally.'}))
    if args.export:
        from pathlib import Path
        dest=Path(args.export)
        if dest.exists():p.error('Refusing to overwrite existing file')
        dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(['n','square_id','x','y','angle']);w.writerows(all_rows)
        print('RESEARCH CSV:',dest)
    print('Dry run only; no portfolio, submission, or Git changes.')
if __name__=='__main__':main()
