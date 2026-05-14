"""Loguru-based logging setup."""
from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger


def setup_logging(level: str = "INFO", file: str | None = None) -> None:
    logger.remove()
    logger.add(sys.stderr, level=level, enqueue=True)
    if file:
        Path(file).parent.mkdir(parents=True, exist_ok=True)
        logger.add(file, level=level, rotation="10 MB", retention="7 days", enqueue=True)
