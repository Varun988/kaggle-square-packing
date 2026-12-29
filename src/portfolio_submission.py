"""Build and independently re-read a full Kaggle CSV from best packings."""
import csv
import math
from pathlib import Path
import numpy as np
from .portfolio import Portfolio
from .scoring import container_length,score
from .validator import validate_packing,validate_axis_aligned_grid

HEADERS=['id','n','square_id','x','y','angle']


def generate(path='outputs/submission_portfolio.csv',directory='outputs/best_packings'):
    store=Portfolio(directory)
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    # Prepare and validate before writing; avoid partial files on errors.
    solutions=[]
    total=0.0
    improved=[]
    for n in range(1,1001):
        a=store.get(n)
        if a.shape!=(n,3) or not np.isfinite(a).all():
            raise ValueError(f'Invalid shape or values for n={n}')
        if (store.directory/f'n{n}.csv').exists():
            validate_packing(a,tolerance=-1e-8)
            improved.append(n)
        else:
            validate_axis_aligned_grid(a)
        total+=score(n,container_length(a))
        solutions.append(a)
    temp=path.with_suffix('.tmp')
    row_id=0
    with temp.open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f)
        writer.writerow(HEADERS)
        for n,a in enumerate(solutions,1):
            for square_id,(x,y,angle) in enumerate(a):
                writer.writerow([row_id,n,square_id,format(x,'.17g'),
                                 format(y,'.17g'),format(angle,'.17g')])
                row_id+=1
    # Reparse the entire serialized submission, including every optimized
    # puzzle, to guard against formatting and rounding errors.
    parsed=0
    with temp.open(newline='',encoding='utf-8') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=HEADERS:
            raise ValueError('Incorrect submission columns')
        for n in range(1,1001):
            rows=[]
            for square_id in range(n):
                row=next(reader,None)
                if row is None:
                    raise ValueError('Missing rows')
                if (int(row['id'])!=parsed or int(row['n'])!=n or
                    int(row['square_id'])!=square_id):
                    raise ValueError('Incorrect id, n or square_id')
                vals=[float(row[k]) for k in ('x','y','angle')]
                if not all(math.isfinite(v) for v in vals):
                    raise ValueError('Nonfinite coordinate')
                rows.append(vals)
                parsed+=1
            a=np.array(rows)
            if n in improved:
                validate_packing(a,tolerance=-1e-8)
            else:
                validate_axis_aligned_grid(a)
        if next(reader,None) is not None:
            raise ValueError('Extra rows')
    if parsed!=500500:
        raise ValueError('Unexpected row count')
    temp.replace(path)
    return {'path':str(path),'rows':parsed,'optimized_puzzles':improved,
            'estimated_score':total}
