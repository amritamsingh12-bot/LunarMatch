"""Strategy D - learned detector-free matcher (LoFTR [28], via kornia).

Needs:  pip install torch kornia   (+ internet once to fetch pretrained weights).
SuperGlue [27] has a non-commercial licence and needs SuperPoint; LoFTR/LightGlue via
kornia are the practical drop-in. The paper's own warning applies [31]: Earth-trained
weights show a domain gap on lunar images -> fine-tune on lunar patches and pass the
checkpoint via `weights=` (see README, 'Learned strategy')."""
import numpy as np
from .base import Strategy, StrategyUnavailable, empty_result
from ..types import MatchResult


class LearnedLoFTR(Strategy):
    name = "learned"
    cost_rank = 3

    def __init__(self, weights=None, pretrained="outdoor", conf_thresh=0.5, device=None):
        self.weights, self.pretrained, self.conf_thresh, self.device = weights, pretrained, conf_thresh, device
        self._model = None

    @classmethod
    def available(cls):
        try:
            import torch, kornia  # noqa
            return True
        except Exception:
            return False

    def _load(self):
        if self._model is None:
            import torch
            from kornia.feature import LoFTR
            dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            m = LoFTR(pretrained=None if self.weights else self.pretrained)
            if self.weights:
                m.load_state_dict(torch.load(self.weights, map_location=dev))
            self._model = m.to(dev).eval()
            self._dev = dev
        return self._model

    def match(self, a, b, ctx):
        if not self.available():
            raise StrategyUnavailable("torch/kornia not installed")
        import torch
        import cv2
        m = self._load()

        def prep(x):
            h, w = x.shape
            h8, w8 = h // 8 * 8, w // 8 * 8
            x = cv2.resize(x, (w8, h8))
            return torch.from_numpy(x)[None, None].float().div(255).to(self._dev), (w / w8, h / h8)

        ta, sa = prep(a)
        tb, sb = prep(b)
        with torch.no_grad():
            out = m({"image0": ta, "image1": tb})        # image0 = A, image1 = B
        k0, k1, conf = out["keypoints0"].cpu().numpy(), out["keypoints1"].cpu().numpy(), out["confidence"].cpu().numpy()
        keep = conf > self.conf_thresh
        if keep.sum() < 4:
            return empty_result(reason="no confident matches")
        pa = (k0[keep] * np.array(sa)).astype(np.float32)
        pb = (k1[keep] * np.array(sb)).astype(np.float32)
        return MatchResult(pa, pb, {"n_raw": int(keep.sum())})
