"""Export current independent portfolio as a complete V7 Kaggle submission.
No external reference bank is imported. Does not upload or change portfolio.
"""
import argparse,csv,json,math,os
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from src.portfolio import Portfolio
from src.scoring import container_length
from src.validator import validate_packing

HEADER=['id','n','square_id','x','y','angle']

def fast_sat(a,clearance=1e-9):
    if a.ndim!=2 or a.shape[1]!=3 or not np.isfinite(a).all():return False
    pairs=cKDTree(a[:,:2]).query_pairs(math.sqrt(2)+1e-6,output_type='ndarray')
    if len(pairs)==0:return True
    i,j=pairs.T
    t=a[:,2];c=np.cos(t);s=np.sin(t)
    u=np.column_stack((c,s));v=np.column_stack((-s,c))
    axes=np.stack((u[i],v[i],u[j],v[j]),axis=1)
    delta=a[j,:2]-a[i,:2]
    ri=.5*(np.abs(np.sum(axes*u[i,None,:],axis=2))+np.abs(np.sum(axes*v[i,None,:],axis=2)))
    rj=.5*(np.abs(np.sum(axes*u[j,None,:],axis=2))+np.abs(np.sum(axes*v[j,None,:],axis=2)))
    penetration=np.min(ri+rj-np.abs(np.sum(axes*delta[:,None,:],axis=2)),axis=1)
    return bool(np.all(penetration<=1e-10))  # exact touching is legal

def export(path,limit=1000):
    if not 1<=limit<=1000:raise ValueError('limit must be 1..1000')
    out=Path(path)
    if out.exists():raise FileExistsError(f'Refusing to overwrite {out}')
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_name(out.name+'.partial')
    if tmp.exists():raise FileExistsError(f'Partial file already exists: {tmp}')
    store=Portfolio();total=0.;idx=0
    try:
        with tmp.open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(HEADER)
            for n in range(1,limit+1):
                a=np.asarray(store.get(n),dtype=float)
                if a.shape!=(n,3) or not np.isfinite(a).all():raise ValueError(f'Invalid shape or nonfinite n={n}')
                if not fast_sat(a):raise ValueError(f'SAT clearance failed for n={n}')
                if n in (27,38,52,67,84):validate_packing(a,tolerance=-1e-8)
                L=container_length(a)
                if L<math.sqrt(n)-1e-7:raise ValueError(f'Impossible L for n={n}')
                total+=L/math.sqrt(n)-1
                for square_id,(x,y,t) in enumerate(a):
                    w.writerow([idx,n,square_id,format(x,'.17g'),format(y,'.17g'),format(t,'.17g')]);idx+=1
        os.replace(tmp,out)
    except BaseException:
        if tmp.exists():tmp.unlink()
        raise
    return {'path':str(out),'puzzles':limit,'rows':idx,'estimated_score':total,'uploaded':False}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',default='outputs/submission_v7.csv')
    p.add_argument('--limit',type=int,default=1000,help='Only for testing; Kaggle score requires all puzzles or partial policy')
    args=p.parse_args()
    print(json.dumps(export(args.output,args.limit),indent=2))
    print('Local export only. Review score and CSV before uploading via Kaggle Submit Prediction.')
if __name__=='__main__':main()
