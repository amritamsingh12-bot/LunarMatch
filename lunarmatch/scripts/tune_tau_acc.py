#!/usr/bin/env python
"""Pick a per-strategy acceptance threshold on A from an outcomes.csv: the lowest tau that rejects every
wrong match seen (or minimises wrong accepts, then correct-lost). Re-run on real labelled outcomes."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd
df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "results/outcomes.csv")
for s in ["classical", "invariant", "structural"]:
    A, ok = df[f"A_{s}"].values, df[f"succ_{s}"].values.astype(bool)
    ver = A > 0
    best = None
    for t in np.arange(0.2, 0.95, 0.05):
        wrong = (ver & (A >= t) & ~ok).sum(); lost = (ver & (A < t) & ok).sum()
        key = (wrong, lost)
        if best is None or key < best[0]:
            best = (key, t)
    print(f"{s:10s} tau_acc={best[1]:.2f}  (wrong accepted={best[0][0]}, correct lost={best[0][1]}, n_verified={ver.sum()})")
