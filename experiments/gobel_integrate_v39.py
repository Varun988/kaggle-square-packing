"""Checkpoint 39: safely integrate independently constructed Goebel strip packings.
Default is dry run. --save is explicit and uses Portfolio.add validation.
Source: Friedman (2009), Section 2, Goebel diagonal strips.
"""
import argparse,json,math
from src.portfolio import Portfolio
from src.scoring import container_length
from src.validator import validate_packing
from experiments.gobel_construct_v38 import construct

def integrate(a_values,save=False,clearance=2e-7):
    portfolio=Portfolio()
    results=[]
    for a in a_values:
        n,candidate=construct(a,clearance)
        validate_packing(candidate,tolerance=-1e-8)
        old=container_length(portfolio.get(n))
        new=container_length(candidate)
        better=new<old-1e-9
        updated=False
        if save and better:
            updated,_,_=portfolio.add(n,candidate,'gobel_diagonal_strip_friedman_2009_v39')
        row={'a':a,'n':n,'before_L':float(old),'candidate_L':float(new),
             'improves':bool(better),'score_gain':float(max(0,(old-new)/math.sqrt(n))),
             'portfolio_updated':bool(updated)}
        print(json.dumps(row),flush=True)
        results.append(row)
    print(json.dumps({'cases':len(results),'improving':sum(r['improves'] for r in results),
                      'potential_score_gain':sum(r['score_gain'] for r in results),
                      'portfolio_updates':sum(r['portfolio_updated'] for r in results),
                      'mode':'save' if save else 'dry_run'}))
    if not save:print('Dry run only; no portfolio updates, submissions, or Git operations.')
    else:print('Portfolio.add only; no Kaggle submission or Git operations.')
    return results

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--a',type=int,nargs='+',default=[4,5,6,7,8])
    p.add_argument('--clearance',type=float,default=2e-7)
    p.add_argument('--save',action='store_true')
    args=p.parse_args()
    if not args.a or any(a<1 or a>30 for a in args.a) or len(set(args.a))!=len(args.a):p.error('a must be unique integers in 1..30')
    integrate(args.a,args.save,args.clearance)
if __name__=='__main__':main()
