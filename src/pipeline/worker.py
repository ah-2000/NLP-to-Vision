"""Launches one indexer per camera. Used by scripts/run_indexer.py."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import List

from loguru import logger

from config.settings import Settings
from src.embeddings import ClipEncoder
from src.storage import ClipBuffer, build_vector_store

from .indexer import Indexer


def run_camera(settings: Settings, camera_id: str, source) -> None:
    encoder = ClipEncoder(
        model_name=settings.embeddings.clip.model,
        pretrained=settings.embeddings.clip.pretrained,
        device=settings.embeddings.clip.device,
    )
    store = build_vector_store(settings.storage)
    clip_buffer = ClipBuffer(
        out_dir="./data/clips",
        buffer_seconds=settings.ingestion.clip_buffer_seconds,
    )
    Indexer(settings, encoder, store, clip_buffer).run(camera_id, source)


def run_all(settings: Settings) -> None:
    enabled = [c for c in settings.cameras if c.enabled]
    if not enabled:
        logger.warning("No enabled cameras in config.")
        return

    # One thread per camera. Models can also be shared if VRAM is tight; for
    # now each worker holds its own to keep things simple.
    with ThreadPoolExecutor(max_workers=len(enabled)) as pool:
        futures = [
            pool.submit(run_camera, settings, c.id, c.source) for c in enabled
        ]
        for fut in futures:
            fut.result()
