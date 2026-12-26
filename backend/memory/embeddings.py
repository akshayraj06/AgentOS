"""Modular embedding providers for AgentOS semantic memory."""

import hashlib
import logging
import math
import threading
import time
from typing import Any, Protocol

from backend.memory.config import get_local_embedding_model

logger = logging.getLogger(__name__)


class EmbeddingProvider(Protocol):
    """Protocol for pluggable text embedding providers."""

    def embed_text(self, text: str) -> list[float]:
        """Generate an embedding vector for a single text string."""
        ...

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embedding vectors for a batch of text strings."""
        ...


class LocalSentenceTransformerProvider:
    """Free local embedding provider using `sentence-transformers` (lazy-loaded)."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = (model_name or get_local_embedding_model()).strip()
        self._model: Any | None = None
        self._lock = threading.Lock()

    def _get_model(self) -> Any:
        """Load the SentenceTransformer model lazily with thread safety."""
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                started = time.perf_counter()
                logger.info(
                    "embedding_model init started model=%s",
                    self.model_name,
                )
                try:
                    from sentence_transformers import SentenceTransformer

                    self._model = SentenceTransformer(self.model_name)
                except Exception as exc:
                    logger.warning(
                        "embedding_model init failed model=%s error=%s duration_ms=%.1f",
                        self.model_name,
                        type(exc).__name__,
                        round((time.perf_counter() - started) * 1000, 1),
                    )
                    raise
                logger.info(
                    "embedding_model init completed model=%s duration_ms=%.1f",
                    self.model_name,
                    round((time.perf_counter() - started) * 1000, 1),
                )
        return self._model

    def embed_text(self, text: str) -> list[float]:
        cleaned = (text or "").strip()
        if not cleaned:
            raise ValueError("Cannot embed empty text.")
        vector = self._get_model().encode(cleaned, normalize_embeddings=True)
        return [float(x) for x in vector]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        cleaned = [(t or "").strip() for t in texts]
        if not cleaned or any(not t for t in cleaned):
            raise ValueError("Cannot embed empty text items.")
        vectors = self._get_model().encode(cleaned, normalize_embeddings=True)
        return [[float(x) for x in vec] for vec in vectors]


class DeterministicFakeEmbeddingProvider:
    """Offline deterministic embedding provider for automated tests."""

    def __init__(self, dimension: int = 32) -> None:
        self.dimension = max(4, dimension)

    def embed_text(self, text: str) -> list[float]:
        cleaned = (text or "").strip().lower()
        if not cleaned:
            raise ValueError("Cannot embed empty text.")

        vector = [0.0] * self.dimension
        tokens = cleaned.split()
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self.dimension
            sign = 1.0 if digest[2] % 2 == 0 else -1.0
            vector[idx] += sign

        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0.0:
            vector[0] = 1.0
            return vector
        return [v / norm for v in vector]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_text(t) for t in texts]
