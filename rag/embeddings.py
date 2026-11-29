"""Embeddings (búsqueda semántica) con la API de Gemini.

Se usa una API en lugar de un modelo local para que la app quepa en los 512 MB de RAM
del plan gratuito de Render: cargar PyTorch y un modelo de embeddings ocuparía más de 1 GB.
"""

from __future__ import annotations

import logging
import time
from typing import Protocol

import numpy as np

from .config import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL

log = logging.getLogger(__name__)


class EmbeddingError(RuntimeError):
    """No se pudo calcular un embedding (límite de uso, clave inválida, sin conexión...)."""


class Embedder(Protocol):
    name: str

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Con vectores de norma 1, el producto punto es la similitud coseno."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


class GeminiEmbedder:
    """gemini-embedding-001 distingue el uso del texto: RETRIEVAL_DOCUMENT para los fragmentos
    y RETRIEVAL_QUERY para las preguntas. Con menos de 3072 dimensiones hay que normalizar a mano.
    """

    batch_size = 100
    retry_delays = (10, 20, 40, 60)  # segundos; el plan gratuito limita las solicitudes por minuto

    def __init__(self, model: str = EMBEDDING_MODEL, dimensions: int = EMBEDDING_DIMENSIONS, client=None):
        self.model = model
        self.dimensions = dimensions
        self.name = f"{model}@{dimensions}"
        self._client = client

    @property
    def client(self):
        if self._client is None:
            from google import genai

            self._client = genai.Client()  # lee GEMINI_API_KEY del entorno
        return self._client

    def _call(self, texts: list[str], task_type: str, retries: int) -> list[list[float]]:
        from google.genai import errors, types

        config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.dimensions)
        for attempt in range(retries + 1):
            try:
                result = self.client.models.embed_content(model=self.model, contents=texts, config=config)
                return [embedding.values for embedding in result.embeddings]
            except errors.APIError as exc:
                retryable = exc.code == 429 or exc.code >= 500
                if not retryable or attempt == retries:
                    raise EmbeddingError(f"Gemini respondió {exc.code}: {exc.message}") from exc
                delay = self.retry_delays[min(attempt, len(self.retry_delays) - 1)]
                log.warning("Gemini respondió %s; reintento en %s s", exc.code, delay)
                time.sleep(delay)
            except Exception as exc:  # red caída, DNS, tiempo de espera agotado
                raise EmbeddingError(f"No se pudo contactar a Gemini: {exc}") from exc
        raise AssertionError("inalcanzable")

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            vectors.extend(self._call(batch, "RETRIEVAL_DOCUMENT", retries=len(self.retry_delays)))
        return normalize(np.asarray(vectors, dtype="float32"))

    def embed_query(self, text: str) -> np.ndarray:
        # Sin reintentos: si falla, la búsqueda sigue solo con BM25 en vez de hacer esperar al usuario.
        return normalize(np.asarray(self._call([text], "RETRIEVAL_QUERY", retries=0), dtype="float32"))[0]
