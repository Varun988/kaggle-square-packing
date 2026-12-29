import argparse
from src.submission import build_submission


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--baseline', default='outputs/submission.csv')
    p.add_argument('--candidate', default='outputs/multistart_n5/best.csv')
    p.add_argument('--output', default='outputs/submission_v2.csv')
    p.add_argument('--n', type=int, default=5)
    args = p.parse_args()
    build_submission(args.baseline, args.candidate, args.output, n=args.n)

if __name__ == '__main__':
    main()
