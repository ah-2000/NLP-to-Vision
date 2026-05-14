"""Video helpers."""
from __future__ import annotations

from pathlib import Path

import cv2


def probe_fps(path: str) -> float:
    cap = cv2.VideoCapture(path)
    try:
        return float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    finally:
        cap.release()


def thumbnail(video_path: str, out_path: str) -> str:
    cap = cv2.VideoCapture(video_path)
    try:
        ok, frame = cap.read()
        if not ok:
            return ""
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(out_path, frame)
        return out_path
    finally:
        cap.release()
