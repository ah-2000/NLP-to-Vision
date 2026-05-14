"""YOLOv11-Nano detector. Triggers downstream embedding only when objects of
interest are present."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np


@dataclass
class Detection:
    label: str
    class_id: int
    confidence: float
    bbox: tuple[int, int, int, int]   # x1, y1, x2, y2


class ObjectDetector:
    def __init__(
        self,
        weights: str = "yolo11n.pt",
        conf: float = 0.35,
        classes: Sequence[int] | None = None,
    ):
        # Lazy import so Ultralytics isn't required unless detection is enabled.
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.conf = conf
        self.classes = list(classes) if classes is not None else None

    def detect(self, frame: np.ndarray) -> List[Detection]:
        results = self.model.predict(
            frame, conf=self.conf, classes=self.classes, verbose=False
        )
        out: List[Detection] = []
        if not results:
            return out
        r = results[0]
        names = r.names
        for box in r.boxes:
            cls_id = int(box.cls.item())
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
            out.append(
                Detection(
                    label=names.get(cls_id, str(cls_id)),
                    class_id=cls_id,
                    confidence=float(box.conf.item()),
                    bbox=(x1, y1, x2, y2),
                )
            )
        return out
