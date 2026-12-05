"""Synthetic lunar test-bed with EXACT ground truth.

Why: real PRADAN data needs a login and there is no public labelled "matching outcome"
dataset for Chandrayaan-2 (paper Section IV). Synthetic relighting of a DEM (which the
report's Phase 3 also proposes) lets you sweep Sun angle, crater density and scale
ratio with known ground-truth homographies.

CAVEAT: results on synthetic data validate the *machinery* (router, calibration,
abstention logic). They are NOT evidence about real Chandrayaan-2 performance.
"""
import cv2
import numpy as np
from .types import ImageMeta


def fractal(n, beta, rng):
    f = np.fft.fftfreq(n)
    r = np.hypot(*np.meshgrid(f, f))
    r[0, 0] = 1
    spec = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / r ** (beta / 2)
    spec[0, 0] = 0
    z = np.real(np.fft.ifft2(spec))
    return z / z.std()


def make_dem(n, gsd, crater_density_km2, rng, return_catalog=False):
    """Height field in metres. crater_density in craters / km^2."""
    h = 1.5 * gsd * fractal(n, 3.3, rng)
    area_km2 = (n * gsd / 1000.0) ** 2
    n_cr = rng.poisson(crater_density_km2 * area_km2)
    catalog = []
    yy, xx = np.mgrid[0:n, 0:n]
    for _ in range(n_cr):
        D = min(160.0, 14.0 / np.sqrt(rng.uniform(0.02, 1.0)))     # px, ~cumulative D^-2
        R = D / 2
        cx, cy = rng.uniform(0, n, 2)
        catalog.append((cx, cy, R))
        x0, x1 = int(max(0, cx - 2 * R)), int(min(n, cx + 2 * R))
        y0, y1 = int(max(0, cy - 2 * R)), int(min(n, cy + 2 * R))
        if x1 <= x0 or y1 <= y0:
            continue
        rr = np.hypot(xx[y0:y1, x0:x1] - cx, yy[y0:y1, x0:x1] - cy) / R
        age = rng.uniform(0.5, 1.0)                                 # degradation
        depth, rim = 0.16 * D * gsd * age, 0.035 * D * gsd * age
        bowl = np.where(rr < 1, -depth * (1 - rr ** 2), 0.0)
        rimh = rim * np.exp(-((rr - 1.0) / 0.3) ** 2)
        h[y0:y1, x0:x1] += bowl + rimh
    h = h.astype(np.float32)
    return (h, np.array(catalog).reshape(-1, 3)) if return_catalog else h


def render(h, gsd, sun_el, sun_az, albedo=None, ambient=0.015, L=0.7):
    """Lunar-Lambert shading + cast shadows. image-up = north, azimuth clockwise from north."""
    el, az = np.radians(sun_el), np.radians(sun_az)
    gy, gx = np.gradient(h, gsd)                                    # d/dy_img (south), d/dx (east)
    nz = 1.0 / np.sqrt(1 + gx ** 2 + gy ** 2)
    nx, ny = -gx * nz, -gy * nz
    s = np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])
    cos_i = np.clip(nx * s[0] + ny * s[1] + nz * s[2], 0, None)
    cos_e = nz
    refl = 2 * L * cos_i / (cos_i + cos_e + 1e-6) + (1 - L) * cos_i
    # cast shadows: march toward the sun
    H, W = h.shape
    xx, yy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    dx, dy = np.sin(az), -np.cos(az)
    tan_e = np.tan(el)
    shadow = np.zeros(h.shape, bool)
    step = 3.0
    max_steps = int(min(120, 4000 / step)) if tan_e > 0.02 else 120
    for k in range(1, max_steps + 1):
        d = k * step
        mx, my = (xx + d * dx).astype(np.float32), (yy + d * dy).astype(np.float32)
        hs = cv2.remap(h.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        shadow |= hs > h + d * gsd * tan_e
    img = np.where(shadow, 0.0, refl) + ambient
    if albedo is not None:
        img = img * albedo
    return img.astype(np.float32)


def to_u8(img):
    lo, hi = np.percentile(img, [0.5, 99.5])
    return np.clip((img - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8)


def make_pair(rng, canvas=640, gsd0=10.0, crater_density=0.5, sun_a=(40, 90), sun_b=(40, 90),
              scale_ratio=1.0, rot_deg=2.0, shift_px=25.0, a_size=384, b_window=520,
              noise=3.0, sensor_b="SYNTH"):
    """Returns dict with img_a, img_b, meta_a, meta_b, dem_a (A frame, metres), H_gt (B->A)."""
    h, cat = make_dem(canvas, gsd0, crater_density, rng, return_catalog=True)
    alb = 1.0 + 0.06 * fractal(canvas, 3.5, rng) + 0.01 * rng.normal(size=h.shape)
    ia = to_u8(render(h, gsd0, *sun_a, albedo=alb))
    ib_full = to_u8(render(h, gsd0, *sun_b, albedo=alb))
    # image A = central crop
    o = (canvas - a_size) // 2
    img_a = ia[o:o + a_size, o:o + a_size].copy()
    dem_a = h[o:o + a_size, o:o + a_size].copy()
    T_a = np.array([[1, 0, -o], [0, 1, -o], [0, 0, 1.0]])           # canvas -> A
    # image B = rotated/shifted/downscaled window of the canvas
    cx = canvas / 2 + rng.uniform(-shift_px, shift_px)
    cy = canvas / 2 + rng.uniform(-shift_px, shift_px)
    th = np.radians(rng.uniform(-rot_deg, rot_deg))
    s = 1.0 / scale_ratio
    out = int(round(b_window * s))
    c, sn = np.cos(th), np.sin(th)
    # canvas -> B : translate window centre to origin, rotate, scale, move to B centre
    M = np.array([[s * c, -s * sn, 0], [s * sn, s * c, 0], [0, 0, 1.0]])
    M[:2, 2] = np.array([out / 2, out / 2]) - M[:2, :2] @ np.array([cx, cy])
    img_b = cv2.warpAffine(ib_full, M[:2], (out, out), flags=cv2.INTER_AREA)
    img_b = np.clip(255 * (img_b / 255.0) ** rng.uniform(0.8, 1.25) + rng.normal(0, noise, img_b.shape),
                    0, 255).astype(np.uint8)
    H_gt = T_a @ np.linalg.inv(M)                                    # B px -> A px
    ca = cat.copy(); ca[:, :2] -= o
    cb = cat.copy(); cb[:, :2] = (M[:2, :2] @ cat[:, :2].T).T + M[:2, 2]; cb[:, 2] *= s
    inside = lambda c, sh: (c[:, 0] > 0) & (c[:, 1] > 0) & (c[:, 0] < sh[1]) & (c[:, 1] < sh[0])
    return dict(img_a=img_a, img_b=img_b, dem_a=dem_a, H_gt=H_gt,
                craters_a=ca[inside(ca, img_a.shape)], craters_b=cb[inside(cb, img_b.shape)],
                meta_a=ImageMeta("SYNTH", gsd0, *sun_a),
                meta_b=ImageMeta("SYNTH", gsd0 * scale_ratio, *sun_b))


def grid_error(H_est, H_gt, shape_a, n=5, margin=24):
    """Mean error (A pixels) of H_est vs H_gt on an n x n grid of A checkpoints."""
    if H_est is None:
        return float("inf")
    h, w = shape_a
    gx, gy = np.meshgrid(np.linspace(margin, w - margin, n), np.linspace(margin, h - margin, n))
    a = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float64).reshape(-1, 1, 2)
    b = cv2.perspectiveTransform(a, np.linalg.inv(H_gt))
    a_est = cv2.perspectiveTransform(b, H_est).reshape(-1, 2)
    return float(np.mean(np.linalg.norm(a_est - a.reshape(-1, 2), axis=1)))


class SimulatedCraterDetector:
    """STAND-IN for a trained crater detector, used ONLY in the synthetic benchmark.
    Takes the ground-truth catalogue and degrades it the way a real detector would:
    illumination-dependent recall (poor at very low and very high Sun), position/radius noise
    and a few false positives. All these numbers are assumptions, not measurements."""
    def __init__(self, craters_a, craters_b, seed=0, fp_rate=0.10, pos_sigma=1.0, min_r=6):
        self.cat = {"a": craters_a, "b": craters_b}
        self.rng = np.random.default_rng(seed)
        self.fp_rate, self.pos_sigma, self.min_r = fp_rate, pos_sigma, min_r

    def __call__(self, img, which, ctx):
        S = ctx["S_" + which][0, 0]
        meta = ctx["meta_" + which]
        c = self.cat[which].copy()
        c[:, :3] *= S                      # to harmonised frame
        c = c[c[:, 2] >= self.min_r]
        recall = max(0.15, 0.9 * np.exp(-((meta.sun_el - 20.0) / 40.0) ** 2))
        keep = self.rng.uniform(size=len(c)) < recall
        c = c[keep]
        c[:, :2] += self.rng.normal(0, self.pos_sigma, c[:, :2].shape)
        c[:, 2] *= self.rng.normal(1.0, 0.08, len(c))
        n_fp = self.rng.poisson(self.fp_rate * max(len(c), 3))
        h, w = img.shape
        fp = np.stack([self.rng.uniform(0, w, n_fp), self.rng.uniform(0, h, n_fp),
                       self.rng.uniform(self.min_r, 3 * self.min_r, n_fp)], 1)
        return np.vstack([c, fp])
