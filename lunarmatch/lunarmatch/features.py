"""Stage 0: pair characterisation (paper Section III-B)."""
import numpy as np
from .types import PairFeatures, ImageMeta
from .craters import default_detector, crater_density_per_km2


def entropy_bits(img):
    h = np.bincount(img.ravel(), minlength=256).astype(float)
    p = h[h > 0] / h.sum()
    return float(-(p * np.log2(p)).sum())


def terrain_stats(dem, gsd):
    """slope (deg) mean and std from a DEM given in metres on a grid of `gsd` m/px."""
    if dem is None:
        return float("nan"), float("nan")
    gy, gx = np.gradient(dem.astype(float), gsd)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    return float(slope.mean()), float(slope.std())


def wrap_angle_diff(a, b):
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def characterise(img_a, img_b, meta_a: ImageMeta, meta_b: ImageMeta, dem=None, dem_gsd=None,
                 ctx=None) -> PairFeatures:
    """img_a/img_b: uint8 gray at a COMMON pixel scale of `dem_gsd` (A frame for the DEM).
    ctx (dict) caches detected craters so the structural strategy can reuse them."""
    ctx = ctx if ctx is not None else {}
    gsd_common = dem_gsd or min(meta_a.gsd, meta_b.gsd)
    slope_mean, rough = terrain_stats(dem, gsd_common) if dem is not None else (float("nan"),) * 2
    det = ctx.get('detector') or default_detector
    craters_a = det(img_a, 'a', ctx)
    ctx["craters_a"] = craters_a
    rho = crater_density_per_km2(craters_a, img_a.shape, gsd_common)
    ent = 0.5 * (entropy_bits(img_a) + entropy_bits(img_b))
    r = max(meta_a.gsd, meta_b.gsd) / min(meta_a.gsd, meta_b.gsd)
    return PairFeatures(
        d_elev=abs(meta_a.sun_el - meta_b.sun_el),
        d_azim=wrap_angle_diff(meta_a.sun_az, meta_b.sun_az),
        e_min=min(meta_a.sun_el, meta_b.sun_el),
        slope_mean=slope_mean, roughness=rough, entropy=ent,
        crater_density=rho, n_craters=len(craters_a), scale_ratio=r,
        sensors=frozenset([meta_a.sensor, meta_b.sensor]))
