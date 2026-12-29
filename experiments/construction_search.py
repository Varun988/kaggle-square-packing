import argparse
import csv
from pathlib import Path
from src.constructions import search
from src.portfolio import Portfolio
from src.scoring import score


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--start',type=int,default=5)
    p.add_argument('--end',type=int,default=12)
    p.add_argument('--angles',type=int,default=13)
    args=p.parse_args()
    if not 1 <= args.start <= args.end <= 30:
        p.error('Require 1 <= start <= end <= 30')
    store=Portfolio()
    rows=[]
    for n in range(args.start,args.end+1):
        before=store.get(n)
        old_L=__import__('src.scoring',fromlist=['container_length']).container_length(before)
        ranked=search(n,angles=args.angles,limit=1)
        L,desc,a=ranked[0]
        accepted,_,_=store.add(n,a,source=f'rotated_lattice_{desc}')
        after_L=__import__('src.scoring',fromlist=['container_length']).container_length(store.get(n))
        record={'n':n,'previous_L':old_L,'construction_L':L,'portfolio_L':after_L,
                'portfolio_score':score(n,after_L),'accepted':accepted,'description':str(desc)}
        rows.append(record)
        print(record,flush=True)
    out=Path('outputs/constructions')
    out.mkdir(parents=True,exist_ok=True)
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('Saved:',out/'summary.csv')
    print('No Kaggle submission created. Previous best packings are preserved.')

if __name__=='__main__':
    main()
