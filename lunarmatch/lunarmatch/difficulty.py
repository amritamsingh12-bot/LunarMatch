"""Stage 1 (v1): transparent rule-based difficulty estimator.
Implements Eq. (1)-(4) of the review paper exactly."""
import math
import numpy as np
from .config import Config
from .types import PairFeatures


def clip01(x):
    return float(min(1.0, max(0.0, x)))


def subscores(f: PairFeatures, cfg: Config):
    # Eq.1  d_sun = max{ 1/2 (de/30 + dphi/90), (15 - e_min)/15 }
    d_sun = max(0.5 * (f.d_elev / cfg.d_elev_norm + f.d_azim / cfg.d_azim_norm),
                (cfg.low_sun_deg - f.e_min) / cfg.low_sun_deg)
    # Eq.2  d_terrain = 1/2 (1 - H/Hmax) + 1/2 (sigma_r / sigma_max)
    rough_term = 0.5 if np.isnan(f.roughness) else f.roughness / cfg.sigma_max
    d_terrain = 0.5 * (1 - f.entropy / cfg.h_max) + 0.5 * clip01(rough_term)
    # Eq.3  d_scale = log r / log r_max
    d_scale = math.log(max(f.scale_ratio, 1.0)) / math.log(cfg.r_max)
    d_sensor = cfg.sensor_difficulty.get(f.sensors, cfg.sensor_default)
    return {"sun": clip01(d_sun), "terrain": clip01(d_terrain),
            "scale": clip01(d_scale), "sensor": clip01(d_sensor)}


def difficulty(d: dict, cfg: Config):
    # Eq.4  D = sum w_k d_k ;  R = 1 - D
    D = sum(cfg.w[k] * d[k] for k in cfg.w)
    return float(D), float(1.0 - D)
