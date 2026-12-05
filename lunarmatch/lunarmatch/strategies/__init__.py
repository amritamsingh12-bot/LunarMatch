from .classical import ClassicalSIFT
from .invariant import InvariantRIFT
from .structural import CraterStructural
from .learned import LearnedLoFTR
from .base import StrategyUnavailable

def default_strategies():
    return {s.name: s for s in (ClassicalSIFT(), InvariantRIFT(), CraterStructural(), LearnedLoFTR())}
