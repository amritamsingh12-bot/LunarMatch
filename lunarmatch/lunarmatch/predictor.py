"""Stage 1 (v2) + Stage 2 (learned routing): per-strategy success predictors.

One gradient-boosted-tree classifier per strategy predicts P(success | pair features).
Router = argmax of predicted success (near-ties broken toward the CHEAPER strategy),
abstain if the best probability < tau. The same probability is the pre-match reliability R.
Trees are used because the paper/report prefer interpretable models over black-box nets.
"""
import numpy as np
import pickle
from sklearn.ensemble import GradientBoostingClassifier
from .types import PairFeatures

COST = {"classical": 0, "invariant": 1, "structural": 2, "learned": 3}
SUB_NAMES = ["sun", "terrain", "scale", "sensor"]
FEATURE_NAMES = PairFeatures.FEATURE_NAMES + [f"d_{k}" for k in SUB_NAMES] + ["D"]


def feature_vector(f: PairFeatures, d: dict, D: float):
    return np.concatenate([f.as_vector(), [d[k] for k in SUB_NAMES], [D]])


class _Const:
    def __init__(self, p): self.p = p
    def predict_proba(self, X): return np.tile([1 - self.p, self.p], (len(X), 1))


class LearnedRouter:
    def __init__(self, tau=0.5, tie=0.05, seed=0):
        self.tau, self.tie, self.seed = tau, tie, seed
        self.models = {}

    def fit(self, X, success: dict):
        """X: (n, F). success: {strategy: (n,) bool array}."""
        for name, y in success.items():
            y = np.asarray(y).astype(int)
            if y.min() == y.max():
                self.models[name] = _Const(float(y[0]))
            else:
                m = GradientBoostingClassifier(n_estimators=80, max_depth=2, learning_rate=0.1,
                                               subsample=0.8, random_state=self.seed)
                self.models[name] = m.fit(X, y)
        return self

    def proba(self, X):
        return {n: m.predict_proba(X)[:, 1] for n, m in self.models.items()}

    @staticmethod
    def choose(p: dict, tau, tie):
        """p: {strategy: prob}. Returns (name|'abstain', prob)."""
        best = max(p.values())
        if best < tau:
            return "abstain", best
        near = [n for n, v in p.items() if v >= best - tie]
        name = min(near, key=lambda n: COST[n])
        return name, p[name]

    # --- plug into LunarMatch(router=...) ---
    def decide(self, f, d, D, R, cfg, available=None):
        x = feature_vector(f, d, D)[None]
        p = {n: float(m.predict_proba(x)[0, 1]) for n, m in self.models.items()
             if available is None or n in available}
        if not p:
            return "abstain", R, "no trained strategy available"
        name, prob = self.choose(p, self.tau, self.tie)
        trace = "learned router: " + ", ".join(f"{n}={v:.2f}" for n, v in p.items())
        return name, prob, trace

    def save(self, path): pickle.dump(self, open(path, "wb"))

    @staticmethod
    def load(path): return pickle.load(open(path, "rb"))
