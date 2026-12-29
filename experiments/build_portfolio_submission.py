import argparse
import json
from src.portfolio_submission import generate


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',default='outputs/submission_portfolio.csv')
    args=p.parse_args()
    print(json.dumps(generate(path=args.output),indent=2))
    print('Local estimate only; submit manually after reviewing.')

if __name__=='__main__':
    main()
