"""Persistent per-puzzle best packings, stored in outputs/best_packings.
Baseline grids are permitted to touch. Optimized candidates require clearance.
"""
import csv
import json
import math
from pathlib import Path
import numpy as np
from .packing import grid_packing
from .scoring import container_length, score
from .validator import validate_packing, validate_axis_aligned_grid


def constructions(n):
    """Valid row-major and column-major square-grid starting layouts.

    These are alternate search starting points, NOT improved upper bounds.
    """
    base = grid_packing(n)
    side = math.ceil(math.sqrt(n))
    idx = np.arange(n)
    column = np.column_stack((idx // side + .5, idx % side + .5, np.zeros(n)))
    return {'row_grid': base, 'column_grid': column}


def read_candidate(path, n):
    with Path(path).open(newline='') as f:
        r = csv.DictReader(f)
        if r.fieldnames != ['square_id','x','y','angle']:
            raise ValueError('Expected square_id,x,y,angle columns')
        rows = list(r)
    if len(rows) != n or sorted(int(x['square_id']) for x in rows) != list(range(n)):
        raise ValueError('Candidate has missing or duplicate square IDs')
    rows.sort(key=lambda x:int(x['square_id']))
    a = np.array([[float(row[k]) for k in ('x','y','angle')] for row in rows])
    if not np.isfinite(a).all():
        raise ValueError('Nonfinite candidate')
    return a


class Portfolio:
    def __init__(self, directory='outputs/best_packings'):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True,exist_ok=True)

    def _paths(self,n):
        return self.directory/f'n{n}.csv', self.directory/f'n{n}.json'

    def get(self,n):
        csvpath, _ = self._paths(n)
        return read_candidate(csvpath,n) if csvpath.exists() else grid_packing(n)

    def add(self,n,candidate,source,clearance=1e-8):
        if not 1 <= n <= 1000:
            raise ValueError('n out of range')
        a = np.asarray(candidate,dtype=float)
        if a.shape != (n,3) or not np.isfinite(a).all():
            raise ValueError('Invalid candidate shape or values')
        # Strict clearance for optimized arrangements, including when
        # importing from a previous run. Touching grid is fallback only.
        validate_packing(a,tolerance=-clearance)
        new_L = container_length(a)
        current = self.get(n)
        old_L = container_length(current)
        if new_L >= old_L - 1e-9:
            return False,old_L,new_L
        csvpath, metapath = self._paths(n)
        # Center translation has no effect on score or overlaps.
        h = (np.abs(np.cos(a[:,2]))+np.abs(np.sin(a[:,2])))/2
        a = a.copy()
        a[:,0] -= np.min(a[:,0]-h)
        a[:,1] -= np.min(a[:,1]-h)
        validate_packing(a,tolerance=-clearance)
        tmp = csvpath.with_suffix('.tmp')
        with tmp.open('w',newline='') as f:
            w = csv.writer(f)
            w.writerow(['square_id','x','y','angle'])
            for i,(x,y,t) in enumerate(a):
                w.writerow([i,format(x,'.17g'),format(y,'.17g'),format(t,'.17g')])
        # Re-read serialized values before committing.
        serialized = read_candidate(tmp,n)
        validate_packing(serialized,tolerance=-clearance)
        if abs(container_length(serialized)-new_L)>1e-8:
            tmp.unlink()
            raise ValueError('Serialization changed the container length')
        tmp.replace(csvpath)
        metapath.write_text(json.dumps({'n':n,'source':source,'L':new_L,
                                         'score':score(n,new_L)},indent=2)+'\n')
        return True,old_L,new_L

    def import_file(self,n,path,source=None):
        return self.add(n,read_candidate(path,n),source or str(path))

    def report(self,top=20):
        records=[]
        for n in range(1,1001):
            a=self.get(n)
            if (self.directory/f'n{n}.csv').exists():
                validate_packing(a,tolerance=-1e-8)
            else:
                validate_axis_aligned_grid(a)
            L=container_length(a)
            records.append({'n':n,'L':L,'score':score(n,L),
                            'baseline_score':score(n,container_length(grid_packing(n))),
                            'optimized':(self.directory/f'n{n}.csv').exists()})
        total=sum(r['score'] for r in records)
        priority=sorted(records,key=lambda r:r['score'],reverse=True)
        return total,priority[:top]
