from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
import numpy as np


@dataclass
class ImageMeta:
    """What we need from the PDS4 label (or from your own sidecar JSON)."""
    sensor: str            # OHRC | TMC2 | IIRS | NAC | WAC | DFSAR | SELENE | SYNTH
    gsd: float             # metres / pixel
    sun_el: float          # solar elevation above local horizon, degrees
    sun_az: float          # solar azimuth, degrees clockwise from image 'up'/north


@dataclass
class PairFeatures:
    """Stage 0 output."""
    d_elev: float
    d_azim: float
    e_min: float
    slope_mean: float
    roughness: float          # std of slope (deg); nan if no DEM
    entropy: float            # bits
    crater_density: float     # per km^2
    n_craters: int
    scale_ratio: float
    sensors: frozenset

    def as_vector(self):
        rough = 7.5 if np.isnan(self.roughness) else self.roughness
        slope = 5.0 if np.isnan(self.slope_mean) else self.slope_mean
        return np.array([self.d_elev, self.d_azim, self.e_min, slope, rough,
                         self.entropy, self.crater_density, self.n_craters,
                         np.log(self.scale_ratio)], dtype=float)

    FEATURE_NAMES = ["d_elev", "d_azim", "e_min", "slope_mean", "roughness",
                     "entropy", "crater_density", "n_craters", "log_scale_ratio"]


@dataclass
class MatchResult:
    pts_a: np.ndarray          # (N,2) in the (harmonised) A frame
    pts_b: np.ndarray          # (N,2) in the (harmonised) B frame
    info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LunarMatchResult:
    status: str                         # "ACCEPT" | "ABSTAIN"
    reason: str
    H: Optional[np.ndarray]             # 3x3, maps B pixels -> A pixels (original frames)
    strategy: Optional[str]
    difficulty: float
    expected_reliability: float         # R (before matching)
    achieved_reliability: Optional[float]   # A (after matching)
    features: Optional[PairFeatures]
    subscores: Dict[str, float]
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    pts_a: Optional[np.ndarray] = None
    pts_b: Optional[np.ndarray] = None
    runtime_s: float = 0.0
