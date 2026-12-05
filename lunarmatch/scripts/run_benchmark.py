#!/usr/bin/env python
"""python scripts/run_benchmark.py --n 150 --seed 0 --out results/
Resumable: re-run the same command until it reports n pairs (each call stops at ~4 min)."""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lunarmatch.benchmark import generate_outcomes, evaluate

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=150)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="results")
ap.add_argument("--eval-only", action="store_true")
ap.add_argument("--train-csv", default=None, help="train v2 router on this outcomes.csv, test on --out one")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
csv = os.path.join(a.out, "outcomes.csv")
if not a.eval_only:
    have = generate_outcomes(a.n, a.seed, csv)
    print(f"{have}/{a.n} pairs generated")
    if have < a.n:
        sys.exit("re-run to continue (resumable)")
table, cal = evaluate(csv, a.out, train_csv=a.train_csv)
print(table.to_string()); print(cal)
