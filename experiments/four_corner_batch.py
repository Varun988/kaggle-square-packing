import csv
import json
import math
from pathlib import Path
from src.four_corner import construct,target_counts
from src.portfolio import Portfolio
from src.scoring import container_length,score
from src.validator import validate_packing

def main():
    store=Portfolio()
    out=Path('outputs/four_corner')
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for n in target_counts():
        k=math.isqrt((n-1)//4)
        candidate=construct(k)
        validate_packing(candidate,tolerance=-1e-8)
        before=container_length(store.get(n))
        accepted=False
        if container_length(candidate)<before-1e-9:
            accepted,_,_=store.add(n,candidate,source='four_corner_v15')
        after=container_length(store.get(n))
        row={'n':n,'k':k,'before_L':before,'candidate_L':container_length(candidate),
             'portfolio_L':after,'accepted':accepted,'score':score(n,after),
             'score_gain':score(n,before)-score(n,after)}
        rows.append(row)
        print(json.dumps(row),flush=True)
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    total,_=store.report(top=1)
    print(f'Portfolio estimated score: {total:.12f}')
    print('No Kaggle submission generated or uploaded.')
if __name__=='__main__':
    main()
