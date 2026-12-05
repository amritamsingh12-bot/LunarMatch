#!/usr/bin/env python
"""60-second demo on a synthetic pair: shows Stage 0->4, the routing trace and the abstain path."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from lunarmatch import LunarMatch
from lunarmatch.synth import make_pair, grid_error, SimulatedCraterDetector

lm = LunarMatch()
cases = {
    "easy: equatorial-like, small dSun":      dict(sun_a=(40, 90), sun_b=(45, 100), crater_density=0.6),
    "hard: low Sun, flipped azimuth, craters": dict(sun_a=(35, 90), sun_b=(8, 250), crater_density=0.8),
    "very hard: grazing Sun, 4x scale, flat":  dict(sun_a=(3, 90), sun_b=(2, 270), scale_ratio=4, crater_density=0.05),
}
for title, kw in cases.items():
    p = make_pair(np.random.default_rng(1), **kw)
    r = lm.run(p["img_a"], p["img_b"], p["meta_a"], p["meta_b"], p["dem_a"],
               crater_detector=SimulatedCraterDetector(p["craters_a"], p["craters_b"]))
    err = grid_error(r.H, p["H_gt"], p["img_a"].shape)
    print(f"\n== {title}\n   D={r.difficulty:.2f} R={r.expected_reliability:.2f} subscores={ {k: round(v,2) for k,v in r.subscores.items()} }"
          f"\n   route: {r.diagnostics['trace']}\n   -> {r.status} ({r.reason})"
          + (f"  true error vs ground truth = {err:.2f} px" if r.H is not None else ""))
