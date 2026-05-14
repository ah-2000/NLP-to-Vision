"""Phase 2 — vision-language embeddings."""
from .clip_encoder import ClipEncoder
from .grounding_dino import GroundingDINO
from .sam2 import SAM2Segmenter

__all__ = ["ClipEncoder", "GroundingDINO", "SAM2Segmenter"]
