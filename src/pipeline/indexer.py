"""Glues Phase 1 -> Phase 2 -> Phase 3 for a single frame stream."""
from __future__ import annotations

import uuid

from loguru import logger

from config.settings import Settings
from src.embeddings import ClipEncoder
from src.ingestion import FrameSampler, MotionFilter, ObjectDetector, StreamReader
from src.storage import ClipBuffer, VectorRecord, VectorStore


class Indexer:
    def __init__(
        self,
        settings: Settings,
        encoder: ClipEncoder,
        store: VectorStore,
        clip_buffer: ClipBuffer,
    ):
        self.settings = settings
        self.encoder = encoder
        self.store = store
        self.clip_buffer = clip_buffer

        ing = settings.ingestion
        self.sampler = FrameSampler(target_fps=ing.target_fps)
        self.motion = (
            MotionFilter(min_area=ing.motion_min_area)
            if ing.motion_method == "mog2"
            else None
        )
        self.detector = (
            ObjectDetector(
                weights=ing.yolo.weights,
                conf=ing.yolo.conf,
                classes=ing.yolo.classes,
            )
            if ing.yolo.enabled
            else None
        )

    def run(self, camera_id: str, source) -> None:
        logger.info("Indexer starting for camera={} source={}", camera_id, source)
        with StreamReader(camera_id=camera_id, source=source) as reader:
            for frame in reader.frames():
                self.clip_buffer.push(camera_id, frame.timestamp, frame.image)

                if self.motion is not None and not self.motion.has_motion(frame.image):
                    continue
                if not self.sampler.should_sample(frame.timestamp):
                    continue

                detections = []
                if self.detector is not None:
                    detections = self.detector.detect(frame.image)
                    if not detections:
                        continue

                vector = self.encoder.encode_image(frame.image)
                record_id = uuid.uuid4().hex
                clip_path = self.clip_buffer.save_clip(
                    camera_id, frame.timestamp, record_id
                )
                record = VectorRecord(
                    id=record_id,
                    vector=vector,
                    camera_id=camera_id,
                    timestamp=frame.timestamp,
                    clip_path=clip_path,
                    metadata={"labels": [d.label for d in detections]},
                )
                self.store.upsert([record])
                logger.debug(
                    "Indexed frame {} ({} detections) -> {}",
                    frame.frame_index, len(detections), clip_path,
                )
