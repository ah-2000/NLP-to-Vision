"""Start the indexing pipeline for one or all configured cameras.

Examples:
    python scripts/run_indexer.py                    # run all enabled cameras
    python scripts/run_indexer.py --source 0         # one-off webcam run
    python scripts/run_indexer.py --source movie.mp4 # one-off file run
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import load_settings
from src.pipeline.worker import run_all, run_camera
from src.utils import setup_logging


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--source", help="Override: single source (path, URL, or webcam index)")
    p.add_argument("--camera-id", default="cli", help="Camera id when --source is used")
    p.add_argument("--config", default=None, help="Path to config.yaml")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    settings = load_settings(args.config)
    setup_logging(settings.logging.level, settings.logging.file)

    if args.source is not None:
        src: str | int = int(args.source) if args.source.isdigit() else args.source
        run_camera(settings, args.camera_id, src)
    else:
        run_all(settings)


if __name__ == "__main__":
    main()
