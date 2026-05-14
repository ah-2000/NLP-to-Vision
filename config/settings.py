"""Typed settings loader. Reads config/config.yaml and merges env overrides."""
from __future__ import annotations

from pathlib import Path
from typing import Any, List, Literal, Union

import yaml
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "config" / "config.yaml"


class CameraConfig(BaseModel):
    id: str
    source: Union[str, int]
    enabled: bool = True


class YoloConfig(BaseModel):
    enabled: bool = True
    weights: str = "yolo11n.pt"
    conf: float = 0.35
    classes: List[int] = Field(default_factory=lambda: [0, 1, 2, 3, 5, 7])


class IngestionConfig(BaseModel):
    target_fps: float = 2.0
    motion_method: Literal["mog2", "none"] = "mog2"
    motion_min_area: int = 500
    yolo: YoloConfig = YoloConfig()
    clip_buffer_seconds: int = 5


class ClipModelConfig(BaseModel):
    model: str = "ViT-B-32"
    pretrained: str = "openai"
    device: Literal["auto", "cuda", "cpu", "mps"] = "auto"


class OptionalModelConfig(BaseModel):
    enabled: bool = False
    weights: str = ""


class EmbeddingsConfig(BaseModel):
    clip: ClipModelConfig = ClipModelConfig()
    grounding_dino: OptionalModelConfig = OptionalModelConfig()
    sam2: OptionalModelConfig = OptionalModelConfig()


class ChromaConfig(BaseModel):
    persist_dir: str = "./chroma_db"


class MilvusConfig(BaseModel):
    host: str = "localhost"
    port: int = 19530
    index_type: str = "IVF_FLAT"
    metric_type: str = "COSINE"


class StorageConfig(BaseModel):
    backend: Literal["chroma", "milvus"] = "chroma"
    collection: str = "surveillance_v1"
    dim: int = 512
    chroma: ChromaConfig = ChromaConfig()
    milvus: MilvusConfig = MilvusConfig()


class SearchConfig(BaseModel):
    top_k: int = 10
    score_threshold: float = 0.22


class DashboardConfig(BaseModel):
    title: str = "NLP-to-Vision Search"
    port: int = 8501


class LoggingConfig(BaseModel):
    level: str = "INFO"
    file: str = "./data/app.log"


class Settings(BaseModel):
    cameras: List[CameraConfig] = Field(default_factory=list)
    ingestion: IngestionConfig = IngestionConfig()
    embeddings: EmbeddingsConfig = EmbeddingsConfig()
    storage: StorageConfig = StorageConfig()
    search: SearchConfig = SearchConfig()
    dashboard: DashboardConfig = DashboardConfig()
    logging: LoggingConfig = LoggingConfig()


def load_settings(path: Path | str | None = None) -> Settings:
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with cfg_path.open("r") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}
    return Settings(**raw)
