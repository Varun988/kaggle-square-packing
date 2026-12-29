import csv
import json
from pathlib import Path
from src.l_extension import construct,counts
from src.portfolio import Portfolio
from src.scoring import container_length,score
from src.validator import validate_packing

def main():
    store=Portfolio()
    out=Path('outputs/l_extension')
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for p in range(2,32):
        n=p*p+1
        a=construct(p)
        validate_packing(a,tolerance=-1e-8)
        before=container_length(store.get(n))
        candidate_L=container_length(a)
        accepted=False
        if candidate_L<before-1e-9:
            accepted,_,_=store.add(n,a,source='l_extension_v16')
        after=container_length(store.get(n))
        row={'n':n,'p':p,'before_L':before,'candidate_L':candidate_L,
             'portfolio_L':after,'accepted':accepted,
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
