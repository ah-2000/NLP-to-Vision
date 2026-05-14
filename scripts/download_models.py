"""Pre-download CLIP and YOLO weights so first run isn't a cold cache."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import load_settings
from src.utils import setup_logging
from loguru import logger


def main() -> None:
    settings = load_settings()
    setup_logging(settings.logging.level)

    logger.info("Fetching CLIP weights: {}/{}", settings.embeddings.clip.model, settings.embeddings.clip.pretrained)
    import open_clip
    open_clip.create_model_and_transforms(
        settings.embeddings.clip.model,
        pretrained=settings.embeddings.clip.pretrained,
    )

    if settings.ingestion.yolo.enabled:
        logger.info("Fetching YOLO weights: {}", settings.ingestion.yolo.weights)
        from ultralytics import YOLO
        YOLO(settings.ingestion.yolo.weights)

    logger.info("Done.")


if __name__ == "__main__":
    main()
