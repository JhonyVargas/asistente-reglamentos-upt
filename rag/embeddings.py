"""Modelo de embeddings (búsqueda semántica)."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .config import EMBEDDING_MODEL


class Embedder(Protocol):
    name: str

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Envuelve un modelo de sentence-transformers.

    Los modelos E5 se entrenaron con prefijos: "passage: " para los documentos y
    "query: " para las preguntas. Sin ellos la calidad de búsqueda cae bastante.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        self.name = model_name
        self._uses_e5_prefixes = "e5" in model_name.lower()
        self._model = None

    @property
    def model(self):
        if self._model is None:  # carga diferida: el modelo pesa ~470 MB
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.name, device="cpu")
        return self._model

    def _encode(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,  # con vectores normalizados, producto punto = similitud coseno
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 64,
        )
        return vectors.astype("float32")

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        prefix = "passage: " if self._uses_e5_prefixes else ""
        return self._encode([prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        prefix = "query: " if self._uses_e5_prefixes else ""
        return self._encode([prefix + text])[0]
