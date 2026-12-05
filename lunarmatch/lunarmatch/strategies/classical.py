"""Strategy A - classical SIFT (Lowe [9]) + Lowe ratio test. RANSAC happens in Stage 4."""
import cv2
import numpy as np
from .base import Strategy, clahe, empty_result
from ..types import MatchResult


class ClassicalSIFT(Strategy):
    name = "classical"
    cost_rank = 0

    def __init__(self, ratio=0.80, nfeatures=4000):
        self.ratio, self.nfeatures = ratio, nfeatures

    def match(self, a, b, ctx):
        sift = cv2.SIFT_create(nfeatures=self.nfeatures, contrastThreshold=0.02)
        ka, da = sift.detectAndCompute(clahe(a), None)
        kb, db = sift.detectAndCompute(clahe(b), None)
        if da is None or db is None or len(ka) < 4 or len(kb) < 4:
            return empty_result(reason="no keypoints")
        knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(db, da, k=2)      # B -> A
        good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < self.ratio * n.distance]
        pa = np.float32([ka[m.trainIdx].pt for m in good]).reshape(-1, 2)
        pb = np.float32([kb[m.queryIdx].pt for m in good]).reshape(-1, 2)
        return MatchResult(pa, pb, {"n_raw": len(good)})
