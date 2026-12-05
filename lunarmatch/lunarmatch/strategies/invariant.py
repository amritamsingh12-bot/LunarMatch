"""Strategy B - illumination / radiation-invariant matching in the spirit of RIFT/RIFT2
(Li et al. [15],[16]): phase-congruency corner detection + a descriptor built from a
log-Gabor Maximum Index Map (MIM) rather than gradients.

This is a compact re-implementation from the published description (not the authors'
code). Differences from RIFT2: no rotation-invariance step (Chandrayaan-2 products are
map-projected, so residual rotation is small); a 4x4x6 descriptor over 48x48 patches.
For publication-grade numbers, swap in the official RIFT2 code behind the same interface.
"""
import cv2
import numpy as np
from .base import Strategy, clahe, empty_result
from ..types import MatchResult

_BANK_CACHE = {}


def _log_gabor_bank(shape, n_scale=4, n_orient=6, min_wl=3.0, mult=2.0, sigma_onf=0.65):
    key = (shape, n_scale, n_orient)
    if key in _BANK_CACHE:
        return _BANK_CACHE[key]
    rows, cols = shape
    fx = np.fft.fftfreq(cols)[None, :].repeat(rows, 0)
    fy = np.fft.fftfreq(rows)[:, None].repeat(cols, 1)
    radius = np.hypot(fx, fy)
    radius[0, 0] = 1.0
    theta = np.arctan2(-fy, fx)
    sint, cost = np.sin(theta), np.cos(theta)
    radial = []
    for s in range(n_scale):
        f0 = 1.0 / (min_wl * mult ** s)
        lg = np.exp(-(np.log(radius / f0) ** 2) / (2 * np.log(sigma_onf) ** 2))
        lg[0, 0] = 0
        radial.append(lg)
    sigma_theta = (np.pi / n_orient) / 1.5
    angular = []
    for o in range(n_orient):
        ang = o * np.pi / n_orient
        ds = sint * np.cos(ang) - cost * np.sin(ang)
        dc = cost * np.cos(ang) + sint * np.sin(ang)
        dth = np.abs(np.arctan2(ds, dc))
        angular.append(np.exp(-dth ** 2 / (2 * sigma_theta ** 2)))
    _BANK_CACHE[key] = (radial, angular, n_orient, n_scale)
    return _BANK_CACHE[key]


def phase_congruency_maps(img, n_scale=4, n_orient=6):
    """Returns (max_moment_map, MIM) following the RIFT recipe."""
    im = img.astype(np.float32) / 255.0
    F = np.fft.fft2(im)
    radial, angular, n_o, n_s = _log_gabor_bank(im.shape, n_scale, n_orient)
    covx2 = covy2 = covxy = 0.0
    amp_sum = np.zeros((n_o,) + im.shape, np.float32)
    for o in range(n_o):
        ang = o * np.pi / n_o
        resp_sum = 0
        amp = 0
        for s in range(n_s):
            e = np.fft.ifft2(F * radial[s] * angular[o])
            resp_sum = resp_sum + e
            amp = amp + np.abs(e)
        amp_sum[o] = amp
        pc = np.abs(resp_sum) / (amp + 1e-4)
        pc = pc * np.minimum(1.0, amp / (amp.mean() + 1e-6))      # suppress flat areas
        c, s_ = np.cos(ang), np.sin(ang)
        covx2 += (pc * c) ** 2
        covy2 += (pc * s_) ** 2
        covxy += pc ** 2 * c * s_
    a, b, c_ = covx2, 2 * covxy, covy2
    root = np.sqrt(b ** 2 + (a - c_) ** 2)
    max_moment = 0.5 * (c_ + a + root)
    mim = np.argmax(amp_sum, axis=0).astype(np.uint8)
    return max_moment.astype(np.float32), mim


class InvariantRIFT(Strategy):
    name = "invariant"
    cost_rank = 1

    def __init__(self, n_kp=1500, patch=48, grid=4, n_orient=6, ratio=0.90):
        self.n_kp, self.patch, self.grid, self.n_orient, self.ratio = n_kp, patch, grid, n_orient, ratio

    def _keypoints(self, mm):
        m = cv2.normalize(mm, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        det = cv2.FastFeatureDetector_create(threshold=12, nonmaxSuppression=True)
        kps = sorted(det.detect(m), key=lambda k: -k.response)
        half = self.patch // 2 + 1
        h, w = mm.shape
        out, occ = [], np.zeros((h // 6 + 1, w // 6 + 1), bool)     # spatial NMS grid
        for k in kps:
            x, y = k.pt
            if half <= x < w - half and half <= y < h - half:
                gi, gj = int(y) // 6, int(x) // 6
                if not occ[gi, gj]:
                    occ[gi, gj] = True
                    out.append((x, y))
                    if len(out) >= self.n_kp:
                        break
        return np.array(out, np.float32).reshape(-1, 2)

    def _describe(self, mim, pts):
        p, g, no = self.patch, self.grid, self.n_orient
        cell = p // g
        desc = np.zeros((len(pts), g * g * no), np.float32)
        onehot = np.stack([(mim == o).astype(np.float32) for o in range(no)], -1)  # H,W,no
        for i, (x, y) in enumerate(pts.astype(int)):
            patch = onehot[y - p // 2:y + p // 2, x - p // 2:x + p // 2]
            cells = patch.reshape(g, cell, g, cell, no).sum((1, 3)).reshape(-1)
            desc[i] = cells / (np.linalg.norm(cells) + 1e-6)
        return desc

    def match(self, a, b, ctx):
        a, b = clahe(a), clahe(b)
        mma, mima = phase_congruency_maps(a)
        mmb, mimb = phase_congruency_maps(b)
        pa, pb = self._keypoints(mma), self._keypoints(mmb)
        if len(pa) < 8 or len(pb) < 8:
            return empty_result(reason="too few keypoints")
        da, db = self._describe(mima, pa), self._describe(mimb, pb)
        knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(db, da, k=2)
        good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < self.ratio * n.distance]
        return MatchResult(pa[[m.trainIdx for m in good]].reshape(-1, 2),
                           pb[[m.queryIdx for m in good]].reshape(-1, 2), {"n_raw": len(good)})
