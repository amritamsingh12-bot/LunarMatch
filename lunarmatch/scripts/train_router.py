#!/usr/bin/env python
"""Train the v2 learned router from the outcome dataset -> results/router_v2.pkl
   python scripts/train_router.py --csv results/outcomes.csv --out results/router_v2.pkl"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd
from lunarmatch.predictor import LearnedRouter, FEATURE_NAMES
from lunarmatch.benchmark import STRATS

ap = argparse.ArgumentParser(); ap.add_argument("--csv", default="results/outcomes.csv")
ap.add_argument("--out", default="results/router_v2.pkl"); ap.add_argument("--tau", type=float, default=0.5)
a = ap.parse_args()
df = pd.read_csv(a.csv)
X = df[[f"x_{n}" for n in FEATURE_NAMES]].values
lr = LearnedRouter(tau=a.tau).fit(X, {s: df[f"succ_{s}"].values for s in STRATS})
lr.save(a.out)
print(f"trained on {len(df)} pairs -> {a.out}")
for s, m in lr.models.items():
    if hasattr(m, "feature_importances_"):
        top = sorted(zip(FEATURE_NAMES, m.feature_importances_), key=lambda t: -t[1])[:4]
        print(f"  {s:10s} top features:", ", ".join(f"{n}={v:.2f}" for n, v in top))
