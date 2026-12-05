"""Strategy C - crater-neighbourhood structural matching (idea of Xie et al. [22]):
craters (not grey levels) are the matching units, each described by the geometry of its
k nearest neighbouring craters (CNSF-style descriptor). Illumination only affects whether
a crater is *detected*, not how it is described.

Compact re-implementation from the published idea; the crater detector is pluggable
(lunarmatch/craters.py). Needs enough craters, which is exactly why the router gates it
on crater density."""
import cv2
import numpy as np
from .base import Strategy, empty_result
from ..craters import default_detector
from ..types import MatchResult


def cnsf_descriptors(c, k=5):
    """c: (N,3) [x,y,r]. Returns (N, 4k) descriptors, valid mask."""
    n = len(c)
    desc = np.zeros((n, 4 * k), np.float32)
    ok = np.zeros(n, bool)
    if n < k + 1:
        return desc, ok
    xy = c[:, :2]
    d = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    for i in range(n):
        idx = np.argsort(d[i])[1:k + 1]
        v = xy[idx] - xy[i]
        dist = np.linalg.norm(v, axis=1)
        ang = np.arctan2(v[:, 1], v[:, 0]) - np.arctan2(v[0, 1], v[0, 0])    # relative to nearest
        feat = np.concatenate([dist / dist.mean(), c[idx, 2] / c[idx, 2].mean(),
                               np.cos(ang), np.sin(ang)])
        desc[i], ok[i] = feat, True
    return desc, ok


def _similarity_consensus(src, dst, thresh, scale_range, max_rot_deg):
    """Best 4-DOF similarity (dst = s R src + t) from exhaustive 2-pair hypotheses.
    Returns boolean inlier mask over the candidate pairs, or None."""
    n = len(src)
    if n < 4:
        return None
    zs, zd = src[:, 0] + 1j * src[:, 1], dst[:, 0] + 1j * dst[:, 1]
    best, best_mask = 0, None
    for i in range(n):
        for j in range(i + 1, n):
            ds, dd = zs[j] - zs[i], zd[j] - zd[i]
            if abs(ds) < 10 or abs(zs[j] - zs[i]) == 0 or abs(zd[j] - zd[i]) < 10:
                continue
            q = dd / ds                                     # complex scale*rotation
            sc, rot = abs(q), abs(np.degrees(np.angle(q)))
            if not (scale_range[0] <= sc <= scale_range[1]) or rot > max_rot_deg:
                continue
            t = zd[i] - q * zs[i]
            mask = np.abs(q * zs + t - zd) < thresh
            # one-to-one: no two inliers may share the same source or destination point
            if len({tuple(np.round(src[k], 1)) for k in np.where(mask)[0]}) < mask.sum() or \
               len({tuple(np.round(dst[k], 1)) for k in np.where(mask)[0]}) < mask.sum():
                continue
            if mask.sum() > best:
                best, best_mask = int(mask.sum()), mask
    return best_mask if best >= 4 else None


class CraterStructural(Strategy):
    name = "structural"
    cost_rank = 2

    min_inliers = 5      # craters are few; a homography needs >=4 pairs, we ask for 5

    def __init__(self, k=4, top=3, min_craters=6, sim_thresh_px=5.0, scale_range=(0.6, 1.6), max_rot_deg=45.0,
                 radius_tol=0.35, max_candidates=150):
        self.k, self.top, self.min_craters, self.sim_thresh = k, top, min_craters, sim_thresh_px
        self.scale_range, self.max_rot_deg = scale_range, max_rot_deg
        self.radius_tol, self.max_candidates = radius_tol, max_candidates

    def match(self, a, b, ctx):
        det = ctx.get("detector") or default_detector
        ca = ctx.get("craters_a")
        if ca is None:
            ca = det(a, "a", ctx)
        cb = det(b, "b", ctx)
        if len(ca) < self.min_craters or len(cb) < self.min_craters:
            return empty_result(reason=f"too few craters ({len(ca)},{len(cb)})")
        da, oka = cnsf_descriptors(ca, min(self.k, len(ca) - 1))
        db, okb = cnsf_descriptors(cb, min(self.k, len(cb) - 1))
        ia, ib = np.where(oka)[0], np.where(okb)[0]
        # candidate pairs: every radius-consistent (A,B) crater pair, ranked by CNSF distance, capped.
        ra, rb = ca[:, 2][:, None], cb[:, 2][None, :]
        radius_ok = np.abs(ra - rb) / np.maximum(ra, rb) < self.radius_tol          # (Na, Nb)
        dist = np.full(radius_ok.shape, np.inf, np.float32)
        if len(ia) and len(ib):
            dist[np.ix_(ia, ib)] = np.linalg.norm(da[ia][:, None] - db[ib][None], axis=-1)
        dist = np.where(np.isinf(dist), 1e3, dist)                                   # no descriptor -> rank last
        ai, bi = np.where(radius_ok)
        order = np.argsort(dist[ai, bi])[: self.max_candidates]
        ai, bi = ai[order], bi[order]
        if len(ai) < 4:
            return empty_result(reason="too few radius-consistent crater pairs")
        pa = ca[ai, :2].astype(np.float32)
        pb = cb[bi, :2].astype(np.float32)
        # prune: exhaustive 2-correspondence similarity search (N is small) with a plausibility prior on
        # scale/rotation, which also rules out the degenerate "everything collapses to a point" model.
        keep = _similarity_consensus(pb, pa, self.sim_thresh, self.scale_range, self.max_rot_deg)
        if keep is None:
            return empty_result(reason="no consistent crater constellation")
        return MatchResult(pa[keep], pb[keep], {"n_raw": int(keep.sum()), "n_craters": (len(ca), len(cb))})
