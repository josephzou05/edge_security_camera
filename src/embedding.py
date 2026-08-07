from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector.astype(np.float32)
    return (vector / norm).astype(np.float32)


@dataclass
class EmbeddingResult:
    vector: list[float]
    dimension: int


class ClipEmbedder:
    """OpenCLIP wrapper used for both image crops and natural-language queries."""

    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "openai", device: str = "cpu") -> None:
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = device
        self._model: Any | None = None
        self._preprocess: Any | None = None
        self._tokenizer: Any | None = None
        self._torch: Any | None = None
        self._load()

    def _load(self) -> None:
        try:
            import open_clip
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "OpenCLIP dependencies are missing. Install requirements on the Jetson before running embeddings."
            ) from exc

        self._torch = torch
        self._model, _, self._preprocess = open_clip.create_model_and_transforms(
            self.model_name,
            pretrained=self.pretrained,
            device=self.device,
        )
        self._tokenizer = open_clip.get_tokenizer(self.model_name)
        self._model.eval()

    @property
    def dimension(self) -> int:
        sample = self.embed_text("dimension probe")
        return sample.dimension

    def embed_image(self, image_path: str | Path) -> EmbeddingResult:
        assert self._torch is not None
        assert self._model is not None
        assert self._preprocess is not None

        image = Image.open(image_path).convert("RGB")
        tensor = self._preprocess(image).unsqueeze(0).to(self.device)
        with self._torch.no_grad():
            features = self._model.encode_image(tensor)
        vector = _normalize(features.detach().cpu().numpy()[0])
        return EmbeddingResult(vector=vector.tolist(), dimension=int(vector.shape[0]))

    def embed_text(self, text: str) -> EmbeddingResult:
        assert self._torch is not None
        assert self._model is not None
        assert self._tokenizer is not None

        tokens = self._tokenizer([text]).to(self.device)
        with self._torch.no_grad():
            features = self._model.encode_text(tokens)
        vector = _normalize(features.detach().cpu().numpy()[0])
        return EmbeddingResult(vector=vector.tolist(), dimension=int(vector.shape[0]))

