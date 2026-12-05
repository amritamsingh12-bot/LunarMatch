"""LunarMatch end-to-end pipeline (paper Fig. 1 / Algorithm 1)."""
import time
import cv2
import numpy as np
from .config import Config
from .types import ImageMeta, LunarMatchResult
from .features import characterise
from .difficulty import subscores, difficulty
from .router import RuleRouter
from .strategies import default_strategies
from .strategies.base import StrategyUnavailable
from .verify import verify


def _gray8(x):
    x = np.asarray(x)
    if x.ndim == 3:
        x = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
    if x.dtype != np.uint8:
        lo, hi = np.percentile(x, [0.5, 99.5])
        x = np.clip((x - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8)
    return x


def _resize(x, s):
    if abs(s - 1) < 1e-3:
        return x
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    return cv2.resize(x, None, fx=s, fy=s, interpolation=interp)


class LunarMatch:
    def __init__(self, cfg: Config = None, router=None, strategies=None):
        self.cfg = cfg or Config()
        self.router = router or RuleRouter()
        self.strategies = strategies or default_strategies()

    def available(self):
        return {n for n, s in self.strategies.items() if s.available()}

    # ------------------------------------------------------------------
    def prepare(self, img_a, img_b, meta_a, meta_b, dem=None):
        """Harmonise to a common pixel scale (the coarser GSD), as in the base paper's
        'resolution resampling' step (to the finer GSD here, so a 4x gap does not shrink the fine image to a few pixels). Returns resampled images, DEM, scale matrices."""
        a, b = _gray8(img_a), _gray8(img_b)
        target = min(meta_a.gsd, meta_b.gsd)   # finer grid: keeps feature scale; capped by max_side
        sa, sb = meta_a.gsd / target, meta_b.gsd / target
        g = min(1.0, self.cfg.max_side / max(a.shape[0] * sa, a.shape[1] * sa,
                                              b.shape[0] * sb, b.shape[1] * sb))
        sa, sb = sa * g, sb * g
        a2, b2 = _resize(a, sa), _resize(b, sb)
        dem2 = None
        if dem is not None:
            dem2 = cv2.resize(dem.astype(np.float32), (a2.shape[1], a2.shape[0]),
                              interpolation=cv2.INTER_AREA)
        S_a, S_b = np.diag([sa, sa, 1.0]), np.diag([sb, sb, 1.0])
        return a2, b2, dem2, S_a, S_b, target / g

    def run(self, img_a, img_b, meta_a: ImageMeta, meta_b: ImageMeta, dem=None,
            force_strategy=None, crater_detector=None, ctx=None) -> LunarMatchResult:
        t0 = time.time()
        cfg = self.cfg
        a, b, dem2, S_a, S_b, gsd = self.prepare(img_a, img_b, meta_a, meta_b, dem)
        ctx = dict(ctx or {})
        ctx.update(detector=crater_detector, meta_a=meta_a, meta_b=meta_b, S_a=S_a, S_b=S_b)
        # Stage 0
        f = characterise(a, b, meta_a, meta_b, dem2, dem_gsd=gsd, ctx=ctx)
        # Stage 1
        d = subscores(f, cfg)
        D, R = difficulty(d, cfg)
        # Stage 2
        if force_strategy:
            chosen, R_used, trace = force_strategy, R, f"forced:{force_strategy}"
        else:
            chosen, R_used, trace = self.router.decide(f, d, D, R, cfg, self.available())
        diag = {"trace": trace, "tried": []}
        base = dict(difficulty=D, expected_reliability=R_used, features=f, subscores=d, diagnostics=diag)
        if chosen == "abstain":
            return LunarMatchResult("ABSTAIN", "predicted reliability too low: " + trace, None, None,
                                    achieved_reliability=None, runtime_s=time.time() - t0, **base)

        chain = [chosen]
        if cfg.escalate and not force_strategy:
            chain += [s for s in cfg.fallback_order if s != chosen and s in self.available()][:1]
        last_reason = ""
        for name in chain:
            # Stage 3: run ONLY the chosen strategy
            try:
                m = self.strategies[name].match(a, b, ctx)
            except StrategyUnavailable as e:
                last_reason = str(e)
                diag["tried"].append((name, "unavailable"))
                continue
            # Stage 4: verification / refinement / achieved reliability
            v = verify(m.pts_a, m.pts_b, a, b, cfg, getattr(self.strategies[name], 'min_inliers', None))
            diag["tried"].append((name, v["reason"] or "verified", v["n_inl"], round(v["A"], 3)))
            if not v["ok"]:
                last_reason = v["reason"]
                continue
            A = v["A"]
            gap_ok = abs(A - R_used) <= cfg.delta
            if A >= cfg.tau_acc.get(name, 0.6) and gap_ok:
                H = np.linalg.inv(S_a) @ v["H"] @ S_b            # back to original pixel frames
                return LunarMatchResult("ACCEPT", f"strategy={name}, A={A:.2f}", H, name,
                                        achieved_reliability=A, pts_a=v["inl_a"], pts_b=v["inl_b"],
                                        runtime_s=time.time() - t0, **base)
            last_reason = f"A={A:.2f} (tau_acc={cfg.tau_acc.get(name, 0.6)}) gap_ok={gap_ok}"
        return LunarMatchResult("ABSTAIN", f"verification failed: {last_reason}", None, chosen,
                                achieved_reliability=None, runtime_s=time.time() - t0, **base)
