"""Embedding service: identical model for ingestion and queries."""

from __future__ import annotations

import logging
import os
import threading
from typing import Iterable

import numpy as np

from app.config import get_settings

logger = logging.getLogger("finbase.embeddings")


class EmbeddingService:
    """Thread-safe singleton embedding encoder."""

    _instance: "EmbeddingService | None" = None
    _lock = threading.Lock()

    def __new__(cls) -> "EmbeddingService":
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialised = False
                cfg = get_settings()
                cls._instance.model_name = cfg.embedding_model
                cls._instance.backend = cfg.embedding_backend.lower()
                cls._instance.dimension = 384
        return cls._instance

    def _init_model(self) -> None:
        settings = get_settings()
        self.model_name = settings.embedding_model
        self.backend = settings.embedding_backend.lower()
        if self.backend == "fastembed":
            from fastembed import TextEmbedding

            threads = max(1, int(os.getenv("EMBEDDING_THREADS", "1")))
            self.model = TextEmbedding(model_name=self.model_name, threads=threads)
            self.dimension = 384
        else:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(self.model_name)
            self.dimension = int(self.model.get_sentence_embedding_dimension() or 384)
        self._initialised = True
        logger.info("Embedding model loaded: %s (%s, dim=%d)", self.model_name, self.backend, self.dimension)

    def encode(self, texts: Iterable[str]) -> list[list[float]]:
        if not self._initialised:
            with self._lock:
                if not self._initialised:
                    self._init_model()
        items = [t.strip() or " " for t in texts]
        if not items:
            return []
        if self.backend == "fastembed":
            vectors = [np.asarray(v, dtype=np.float32) for v in self.model.embed(items)]
        else:
            vectors = list(self.model.encode(items, normalize_embeddings=True, batch_size=64, show_progress_bar=False))
        normalised = []
        for vec in vectors:
            norm = float(np.linalg.norm(vec))
            normalised.append((vec / norm if norm > 0 else vec).tolist())
        return normalised

    def encode_one(self, text: str) -> list[float]:
        return self.encode([text])[0]


def get_embedding_service() -> EmbeddingService:
    return EmbeddingService()
