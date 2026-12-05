"""Stage 4: geometric verification, refinement and achieved-reliability score A
(paper Algorithm 1, lines 15-20)."""
import cv2
import numpy as np


def _rmse(H, pa, pb):
    q = cv2.perspectiveTransform(pb.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum((q - pa) ** 2, axis=1))))


def _h_sane(H, shape_b):
    if H is None or not np.all(np.isfinite(H)):
        return False
    det = np.linalg.det(H[:2, :2])
    if det <= 0:
        return False
    s = np.sqrt(det)
    if not (0.4 < s < 2.5):
        return False
    if abs(H[2, 0]) > 2e-3 or abs(H[2, 1]) > 2e-3:
        return False
    h, w = shape_b
    c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    q = cv2.perspectiveTransform(c, H.astype(np.float64)).reshape(-1, 2)
    return bool(cv2.isContourConvex(q.astype(np.float32)))


def _spread(H, pa_in, shape_a, shape_b):
    """convex-hull area of inliers / estimated overlap area, clipped to [0,1] after /0.5."""
    ha, wa = shape_a
    hb, wb = shape_b
    corners = np.float32([[0, 0], [wb, 0], [wb, hb], [0, hb]]).reshape(-1, 1, 2)
    qb = cv2.perspectiveTransform(corners, H.astype(np.float64)).reshape(-1, 2).astype(np.float32)
    rect = np.float32([[0, 0], [wa, 0], [wa, ha], [0, ha]])
    area, inter = cv2.intersectConvexConvex(qb, rect)
    if area <= 1 or len(pa_in) < 3:
        return 0.0
    hull = cv2.convexHull(pa_in.astype(np.float32))
    return float(min(1.0, (cv2.contourArea(hull) / area) / 0.5))


def lk_refine(img_a, img_b, pa, pb, max_shift=2.0, win=21):
    """Sub-pixel tightening of B-points by Lucas-Kanade (paper [44]). Moves a point only if
    forward-backward consistent and within max_shift px; otherwise keeps it."""
    H_ = max(img_a.shape[0], img_b.shape[0]); W_ = max(img_a.shape[1], img_b.shape[1])
    pad = lambda x: cv2.copyMakeBorder(x, 0, H_ - x.shape[0], 0, W_ - x.shape[1], cv2.BORDER_CONSTANT)
    img_a, img_b = pad(img_a), pad(img_b)       # LK needs equal sizes; top-left padding keeps coordinates
    p0 = pa.reshape(-1, 1, 2).astype(np.float32)
    guess = pb.reshape(-1, 1, 2).astype(np.float32)
    lk = dict(winSize=(win, win), maxLevel=2,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    # track A -> B starting from the current B location
    p1, st, _ = cv2.calcOpticalFlowPyrLK(img_a, img_b, p0, guess.copy(),
                                         flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
    p0b, st2, _ = cv2.calcOpticalFlowPyrLK(img_b, img_a, p1, p0.copy(),
                                           flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
    fb = np.linalg.norm(p0b - p0, axis=2).ravel()
    shift = np.linalg.norm(p1 - guess, axis=2).ravel()
    good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0) & (shift < max_shift)
    out = pb.copy()
    out[good] = p1.reshape(-1, 2)[good]
    return out, int(good.sum())


def verify(pa, pb, img_a, img_b, cfg, min_inliers=None):
    """Returns dict with H (B->A in the matching frame), A (achieved reliability), flags."""
    mi = min_inliers or cfg.min_inliers
    res = dict(H=None, A=0.0, n_raw=len(pa), n_inl=0, rmse=np.inf, spread=0.0, ok=False, reason="")
    if len(pa) < mi:
        res["reason"] = f"only {len(pa)} raw matches"
        return res
    if len(pa) < 20:
        # scarce data -> a 4-DOF similarity is the safer model (MAGSAC++ homography is unstable here)
        M, mask = cv2.estimateAffinePartial2D(pb.astype(np.float64), pa.astype(np.float64),
                                              method=cv2.RANSAC, ransacReprojThreshold=cfg.ransac_thresh_px,
                                              maxIters=5000, confidence=0.999)
        H = None if M is None else np.vstack([M, [0, 0, 1.0]])
        res["model"] = "similarity"
    else:
        H, mask = cv2.findHomography(pb.astype(np.float64), pa.astype(np.float64), cv2.USAC_MAGSAC,
                                     cfg.ransac_thresh_px, maxIters=5000, confidence=0.999)
        res["model"] = "homography"
    if H is None or mask is None:
        res["reason"] = "robust estimation failed"
        return res
    inl = mask.ravel().astype(bool)
    if inl.sum() < mi:
        res["reason"] = f"only {inl.sum()} inliers"
        return res
    pa_i, pb_i = pa[inl], pb[inl]
    if cfg.lk_refine and res["model"] == "homography":
        pb_ref, n_moved = lk_refine(img_a, img_b, pa_i, pb_i)
        H2, m2 = cv2.findHomography(pb_ref.astype(np.float64), pa_i.astype(np.float64),
                                    cv2.USAC_MAGSAC, cfg.ransac_thresh_px / 2, maxIters=3000)
        # keep refinement only if it does not change the model grossly and tightens residual
        if H2 is not None and _h_sane(H2, img_b.shape) and m2.sum() >= mi:
            if _rmse(H2, pa_i, pb_i) < cfg.ransac_thresh_px:
                H = H2
                res["lk_moved"] = n_moved
    if not _h_sane(H, img_b.shape):
        res["reason"] = "degenerate homography"
        return res
    r = _rmse(H, pa_i, pb_i)
    sp = _spread(H, pa_i, img_a.shape, img_b.shape)
    c_cnt = min(1.0, inl.sum() / 30.0)
    c_ratio = min(1.0, (inl.sum() / max(len(pa), 1)) / 0.25)
    c_res = float(np.exp(-r / 2.0))
    A = (c_cnt * c_ratio * max(sp, 1e-3) * c_res) ** 0.25
    res.update(H=H, A=float(A), n_inl=int(inl.sum()), rmse=r, spread=sp, ok=True,
               inl_a=pa_i, inl_b=pb_i)
    return res
