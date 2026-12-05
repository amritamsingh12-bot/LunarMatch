"""All tunable numbers live here.

Every weight and threshold below is an ILLUSTRATIVE STARTING VALUE taken from the
review paper (Section III-C/D). They are meant to be calibrated against real
outcomes (see scripts/run_benchmark.py) and then replaced by the learned
predictor (lunarmatch/predictor.py).
"""
from dataclasses import dataclass, field


@dataclass
class Config:
    # ---- Difficulty estimation (paper Eq. 1-4) ----
    w: dict = field(default_factory=lambda: {"sun": 0.40, "terrain": 0.25,
                                             "scale": 0.15, "sensor": 0.20})
    d_elev_norm: float = 30.0      # deg, Eq.1 first term
    d_azim_norm: float = 90.0      # deg, Eq.1 first term
    low_sun_deg: float = 15.0      # deg, Eq.1 second term
    h_max: float = 8.0             # bits, max entropy of an 8-bit image
    sigma_max: float = 15.0        # deg, max slope-std used to normalise roughness
    r_max: float = 300.0           # Eq.3 (a little above the OHRC-IIRS gap ~270x)
    # Sensor-pair look-up (paper: "filled first from the base paper").
    # Values are placeholders you should re-fill from your own benchmark.
    sensor_difficulty: dict = field(default_factory=lambda: {
        frozenset(["OHRC", "TMC2"]): 0.35,
        frozenset(["OHRC", "NAC"]): 0.50,
        frozenset(["TMC2", "NAC"]): 0.30,
        frozenset(["IIRS", "WAC"]): 0.60,
        frozenset(["OHRC", "IIRS"]): 0.70,
        frozenset(["DFSAR", "SELENE"]): 1.00,   # 4 of 5 methods failed in [3]
        frozenset(["SYNTH"]): 0.20,
    })
    sensor_default: float = 0.50

    # ---- Router (paper Section III-D) ----
    tau_rej: float = 0.30          # abstain if R < tau_rej
    shadow_dsun: float = 0.70      # "heavily shadowed" if d_sun >= this
    rho_min: float = 0.30          # craters / km^2 needed for structural matching
    n_crater_min: int = 8          # and at least this many craters detected
    d_easy: float = 0.25
    d_moderate: float = 0.60
    dscale_max_invariant: float = 0.50
    # fallback order if the chosen strategy is unavailable / fails verification
    fallback_order: tuple = ("learned", "invariant", "classical")
    escalate: bool = False         # try the next fallback once if verification fails

    # ---- Verification / confidence (paper Stage 4, Algorithm 1 l.15-20) ----
    ransac_thresh_px: float = 3.0
    min_inliers: int = 8
    # Per-strategy acceptance threshold on achieved reliability A. A is NOT comparable across strategies
    # (a correct crater match has few inliers, so A~0.5; a wrong SIFT match can also reach ~0.5).
    # Values below were picked on synthetic seed-0 data (scripts/tune_tau_acc.py) -> RE-TUNE on real data.
    tau_acc: dict = field(default_factory=lambda: {"classical": 0.60, "invariant": 0.70,
                                                   "structural": 0.35, "learned": 0.60})
    delta: float = 0.60            # ... and |A - R| <= delta (calibration-gap check)
    lk_refine: bool = True

    # ---- Pre-processing ----
    clahe_clip: float = 3.0
    max_side: int = 1024           # images larger than this are downsampled for matching
