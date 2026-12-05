"""Stage 2: adaptive strategy selection (paper Section III-D).
First rule that fits wins. Returns (strategy_name | 'abstain', human-readable trace)."""
from .config import Config
from .types import PairFeatures


def route_rules(f: PairFeatures, d: dict, D: float, R: float, cfg: Config, available=None):
    available = available or {"classical", "invariant", "structural", "learned"}
    if R < cfg.tau_rej:
        return "abstain", f"R={R:.2f} < tau_rej={cfg.tau_rej}"
    crater_ok = f.crater_density >= cfg.rho_min and f.n_craters >= cfg.n_crater_min
    if d["sun"] >= cfg.shadow_dsun and crater_ok:
        choice, why = "structural", f"heavy shadow (d_sun={d['sun']:.2f}) and craters ok"
    elif D <= cfg.d_easy:
        choice, why = "classical", f"easy pair (D={D:.2f} <= {cfg.d_easy})"
    elif D <= cfg.d_moderate and d["scale"] <= cfg.dscale_max_invariant:
        choice, why = "invariant", f"moderate pair (D={D:.2f}), scale gap not extreme"
    else:
        choice, why = "learned", f"ambiguous/hard pair (D={D:.2f}) -> learned fallback"
    if choice not in available:
        for alt in cfg.fallback_order:
            if alt in available:
                return alt, why + f"; '{choice}' unavailable -> '{alt}'"
        return "abstain", why + "; no strategy available"
    return choice, why


class RuleRouter:
    """v1 router: transparent rules + Eq.4 reliability."""
    def decide(self, f, d, D, R, cfg, available=None):
        name, trace = route_rules(f, d, D, R, cfg, available)
        return name, R, trace
