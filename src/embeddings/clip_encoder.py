"""CLIP image + text encoder. L2-normalized output for cosine search."""
from __future__ import annotations

from typing import List, Sequence

import numpy as np


def _resolve_device(pref: str) -> str:
    import torch
    if pref == "cuda" and torch.cuda.is_available():
        return "cuda"
    if pref == "mps" and torch.backends.mps.is_available():
        return "mps"
    if pref == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return "cpu"


class ClipEncoder:
    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
        device: str = "auto",
    ):
        import open_clip
        import torch

        self.device = _resolve_device(device)
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.model.eval().to(self.device)
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self._torch = torch

    @property
    def dim(self) -> int:
        return int(self.model.visual.output_dim)

    def encode_image(self, image_bgr: np.ndarray) -> np.ndarray:
        from PIL import Image

        rgb = image_bgr[:, :, ::-1]
        pil = Image.fromarray(rgb)
        tensor = self.preprocess(pil).unsqueeze(0).to(self.device)
        with self._torch.no_grad():
            feats = self.model.encode_image(tensor)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy()[0].astype("float32")

    def encode_text(self, queries: Sequence[str]) -> np.ndarray:
        tokens = self.tokenizer(list(queries)).to(self.device)
        with self._torch.no_grad():
            feats = self.model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().astype("float32")
