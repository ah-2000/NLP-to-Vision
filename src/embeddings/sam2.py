"""Stub — SAM 2 segmentation / pixel-perfect tracking.

Wire up the `segment-anything-2` package when ready."""
from __future__ import annotations

from typing import List

import numpy as np


class SAM2Segmenter:
    def __init__(self, weights: str = ""):
        self.weights = weights
        self._model = None

    def segment(
        self,
        frame: np.ndarray,
        boxes: List[tuple[int, int, int, int]],
    ) -> List[np.ndarray]:
        raise NotImplementedError(
            "SAM 2 is stubbed. Install segment-anything-2 and implement "
            "load + predict here."
        )
