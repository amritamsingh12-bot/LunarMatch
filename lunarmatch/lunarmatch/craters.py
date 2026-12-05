"""Crater detection = a PLUG-IN POINT.

Contract:  detector(img_u8, which, ctx) -> float array (N,3) of [x, y, radius_px]
           `which` is 'a' or 'b'; `ctx` carries meta_a/meta_b/S_a/S_b for detectors that need them.

* `default_detector`  - weak classical LoG-on-local-contrast blob detector. It cannot reliably tell
  craters from fractal texture; it exists so the code runs without a trained model. Do NOT trust its
  crater counts on real data.
* For real Chandrayaan-2 data, plug in a trained CNN/YOLO crater detector (e.g. Silburt et al. [21])
  via `LunarMatch.run(..., crater_detector=my_detector)`.
* `lunarmatch.synth.SimulatedCraterDetector` is used by the synthetic benchmark.
"""
import cv2
import numpy as np


def default_detector(img, which=None, ctx=None, thr=0.3, min_r=4, max_r=28, max_n=80):
    from skimage.feature import blob_log
    g = cv2.GaussianBlur(cv2.medianBlur(img, 3), (0, 0), 1.5).astype(np.float32)
    e = np.abs(g - cv2.GaussianBlur(g, (0, 0), 14)) / 60.0
    b = blob_log(np.clip(e, 0, 1), min_sigma=min_r, max_sigma=max_r, num_sigma=8, threshold=thr, overlap=0.5)
    if len(b) == 0:
        return np.zeros((0, 3), float)
    strength = e[b[:, 0].astype(int), b[:, 1].astype(int)]
    b = b[np.argsort(-strength)][:max_n]
    return np.stack([b[:, 1], b[:, 0], b[:, 2] * np.sqrt(2)], 1).astype(float)


def crater_density_per_km2(craters, shape, gsd):
    area_km2 = shape[0] * shape[1] * (gsd / 1000.0) ** 2
    return len(craters) / max(area_km2, 1e-9)
