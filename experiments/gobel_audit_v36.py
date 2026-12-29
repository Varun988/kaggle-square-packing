"""Read-only audit of published Goebel strip bounds. Friedman (2009), Section 2."""
import argparse, csv, json, math
from collections import defaultdict

def gobel(a):
    if not isinstance(a, int) or a < 1: raise ValueError('positive integer required')
    return a*a+a+3+math.floor((a-1)*math.sqrt(2)), a+1+1/math.sqrt(2)

def load_lengths(path):
    bounds, counts, seen = {}, defaultdict(int), set()
    with open(path, newline='', encoding='utf-8') as f:
        reader=csv.DictReader(f)
        if not {'n','square_id','x','y','angle'}.issubset(reader.fieldnames or []):
            raise ValueError('Missing submission columns')
        for row in reader:
            n,sid=int(row['n']),int(row['square_id'])
            if n<1 or not 0<=sid<n or (n,sid) in seen: raise ValueError('Invalid or duplicate square')
            seen.add((n,sid))
            x,y,t=(float(row[k]) for k in ('x','y','angle'))
            if not all(math.isfinite(v) for v in (x,y,t)): raise ValueError('Nonfinite coordinate')
            r=(abs(math.cos(t))+abs(math.sin(t)))/2
            q=(x-r,x+r,y-r,y+r)
            if n not in bounds: bounds[n]=list(q)
            else:
                b=bounds[n]; b[0]=min(b[0],q[0]); b[1]=max(b[1],q[1]); b[2]=min(b[2],q[2]); b[3]=max(b[3],q[3])
            counts[n]+=1
    if any(count!=n for n,count in counts.items()): raise ValueError('Incomplete puzzle')
    return {n:max(b[1]-b[0],b[3]-b[2]) for n,b in bounds.items()}

def audit(lengths, max_n=1000):
    rows=[]; a=1
    while True:
        n,L=gobel(a)
        if n>max_n: break
        current=lengths.get(n)
        rows.append(dict(a=a,n=n,published_upper_L=round(L,12),current_L=None if current is None else round(current,12),potential_score_gain=None if current is None else round(max(0,current-L)/math.sqrt(n),12),status='missing' if current is None else ('gap' if current>L+1e-7 else 'at_or_below_bound')))
        a+=1
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--submission',default='outputs/submission_v6.csv')
    p.add_argument('--output',default='')
    args=p.parse_args()
    rows=audit(load_lengths(args.submission))
    for r in rows: print(json.dumps(r))
    print(json.dumps({'potential_gain_if_all_bounds_realized':round(sum(r['potential_score_gain'] or 0 for r in rows),12),'note':'Theoretical bounds only; not validated coordinates.'}))
    if args.output:
        from pathlib import Path
        out=Path(args.output)
        if out.resolve()==Path(args.submission).resolve(): raise ValueError('Cannot overwrite input')
        out.parent.mkdir(parents=True,exist_ok=True)
        with out.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        print('WROTE AUDIT:',out)
if __name__=='__main__': main()
