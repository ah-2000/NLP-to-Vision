"""MOG2-based motion gate. Cheap pre-filter before YOLO/CLIP."""
from __future__ import annotations

import cv2
import numpy as np


class MotionFilter:
    def __init__(self, min_area: int = 500, history: int = 200, var_threshold: float = 25.0):
        self.min_area = min_area
        self._bg = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold, detectShadows=False
        )

    def has_motion(self, frame: np.ndarray) -> bool:
        mask = self._bg.apply(frame)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return any(cv2.contourArea(c) >= self.min_area for c in contours)
