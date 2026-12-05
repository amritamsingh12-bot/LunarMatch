#!/usr/bin/env python
"""Run LunarMatch on two REAL images.

  python scripts/match_pair.py --a ohrc.tif --b tmc2.tif \
      --meta-a ohrc.xml --meta-b tmc2.xml [--dem dem_in_A_frame.tif] [--router results/router_v2.pkl]

Inputs must be map-projected (GeoTIFF/PNG). PDS4 .img/.xml products: convert first, e.g.
  gdal_translate -of GTiff product.xml product.tif
Metadata: a PDS4 .xml label (see lunarmatch/metadata.py - element names need checking against a real
label) or a small JSON {"sensor":"OHRC","gsd":0.27,"sun_el":31.2,"sun_az":104.0}.
The DEM (metres) must be resampled onto image A's pixel grid. Without --dem the terrain term uses
neutral defaults and crater density comes from the (weak) default detector - plug in a real one.
"""
import argparse, os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import cv2, numpy as np
from lunarmatch import LunarMatch
from lunarmatch.metadata import parse_pds4_label, load_meta_json
from lunarmatch.predictor import LearnedRouter

ap = argparse.ArgumentParser()
for k in ("a", "b", "meta_a", "meta_b"):
    ap.add_argument("--" + k.replace("_", "-"), required=True)
ap.add_argument("--dem"); ap.add_argument("--router"); ap.add_argument("--out", default="match_result")
a = ap.parse_args()

load = lambda p: load_meta_json(p) if p.endswith(".json") else parse_pds4_label(p)
ia, ib = cv2.imread(a.a, cv2.IMREAD_UNCHANGED), cv2.imread(a.b, cv2.IMREAD_UNCHANGED)
dem = cv2.imread(a.dem, cv2.IMREAD_UNCHANGED).astype(np.float32) if a.dem else None
router = LearnedRouter.load(a.router) if a.router else None
lm = LunarMatch(router=router) if router else LunarMatch()
res = lm.run(ia, ib, load(a.meta_a), load(a.meta_b), dem)
print(f"status={res.status}  strategy={res.strategy}  D={res.difficulty:.2f}  R={res.expected_reliability:.2f}"
      f"  A={res.achieved_reliability}\nreason: {res.reason}\ntrace: {res.diagnostics['trace']}")
if res.H is not None:
    np.savetxt(a.out + "_H_B_to_A.txt", res.H)
    h, w = ia.shape[:2]
    warped = cv2.warpPerspective(ib, res.H, (w, h))
    cv2.imwrite(a.out + "_B_warped_to_A.png", warped)
    print("saved", a.out + "_H_B_to_A.txt", "and warped overlay")
