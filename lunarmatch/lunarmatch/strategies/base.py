import cv2
import numpy as np
from ..types import MatchResult


class StrategyUnavailable(RuntimeError):
    pass


class Strategy:
    name = "base"
    cost_rank = 0   # used by the learned router to break near-ties in favour of cheaper methods

    @classmethod
    def available(cls) -> bool:
        return True

    def match(self, a: np.ndarray, b: np.ndarray, ctx: dict) -> MatchResult:
        raise NotImplementedError


def clahe(img, clip=3.0):
    return cv2.createCLAHE(clip, (8, 8)).apply(img)


def empty_result(**info):
    return MatchResult(np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32), dict(info))
