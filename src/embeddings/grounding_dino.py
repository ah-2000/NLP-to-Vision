"""Stub — open-vocabulary detection with Grounding DINO.

Wire up the `groundingdino-py` package when ready. Kept as a stub so the rest
of the pipeline can import the class without pulling heavy deps."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class GroundedDetection:
    phrase: str
    confidence: float
    bbox: tuple[int, int, int, int]


class GroundingDINO:
    def __init__(self, weights: str = ""):
        self.weights = weights
        self._model = None  # load lazily when wired up

    def detect(self, frame: np.ndarray, text_prompt: str) -> List[GroundedDetection]:
        raise NotImplementedError(
            "Grounding DINO is stubbed. Install groundingdino-py and implement "
            "load + predict here."
        )
