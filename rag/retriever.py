"""Recuperación híbrida: búsqueda semántica (FAISS) + léxica (BM25) fusionadas con RRF.

- La búsqueda semántica entiende sinónimos y paráfrasis ("jalar un curso" ~ "desaprobar una asignatura").
- BM25 acierta en términos exactos: números de artículo, siglas, nombres de trámites.
- Reciprocal Rank Fusion (RRF) combina ambos rankings sin tener que calibrar sus puntajes:
  score(d) = Σ 1 / (k + rank_i(d))
Si la búsqueda semántica no está disponible (sin API key o la API falla), se usa solo BM25.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .chunking import Chunk
from .config import TOP_K
from .embeddings import Embedder, EmbeddingError
from .index import KnowledgeBase
from .text import tokenize

log = logging.getLogger(__name__)


@dataclass
class Hit:
    chunk: Chunk
    score: float  # puntaje RRF
    dense_rank: int | None  # posición en la búsqueda semántica (1 = mejor)
    sparse_rank: int | None  # posición en BM25
    similarity: float | None  # similitud coseno con la pregunta


class HybridRetriever:
    def __init__(self, kb: KnowledgeBase, embedder: Embedder | None, rrf_k: int = 60, candidates: int = 30):
        self.kb = kb
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.candidates = candidates

    @property
    def semantic_enabled(self) -> bool:
        return self.kb.vector_index is not None and self.embedder is not None

    def search(self, queries: str | list[str], k: int = TOP_K, doc_ids: set[str] | None = None) -> list[Hit]:
        """Busca con una o varias consultas y devuelve los k mejores fragmentos fusionados."""
        if isinstance(queries, str):
            queries = [queries]
        chunks = self.kb.chunks
        allowed = np.array([not doc_ids or chunk.doc_id in doc_ids for chunk in chunks])
        use_semantic = self.semantic_enabled

        fused: dict[int, float] = defaultdict(float)
        dense_rank: dict[int, int] = {}
        sparse_rank: dict[int, int] = {}
        similarity: dict[int, float] = {}

        for query in queries:
            # 1) Semántica: FAISS devuelve todos los fragmentos ordenados por similitud.
            if use_semantic:
                try:
                    query_vector = self.embedder.embed_query(query)[None, :]
                except EmbeddingError as exc:
                    log.warning("Búsqueda semántica no disponible, sigo solo con BM25: %s", exc)
                    use_semantic = False
            if use_semantic:
                scores, ids = self.kb.vector_index.search(query_vector, len(chunks))
                dense = [(int(i), float(s)) for i, s in zip(ids[0], scores[0], strict=True) if i >= 0 and allowed[i]]
                for rank, (i, score) in enumerate(dense[: self.candidates], start=1):
                    fused[i] += 1 / (self.rrf_k + rank)
                    dense_rank[i] = min(rank, dense_rank.get(i, rank))
                    similarity[i] = max(score, similarity.get(i, score))

            # 2) Léxica: BM25 sobre los mismos fragmentos (solo los que comparten algún término).
            bm25_scores = self.kb.bm25.get_scores(tokenize(query))
            sparse = [int(i) for i in np.argsort(-bm25_scores) if bm25_scores[i] > 0 and allowed[i]]
            for rank, i in enumerate(sparse[: self.candidates], start=1):
                fused[i] += 1 / (self.rrf_k + rank)
                sparse_rank[i] = min(rank, sparse_rank.get(i, rank))

        best = sorted(fused, key=fused.__getitem__, reverse=True)[:k]
        return [
            Hit(
                chunk=chunks[i],
                score=fused[i],
                dense_rank=dense_rank.get(i),
                sparse_rank=sparse_rank.get(i),
                similarity=similarity.get(i),
            )
            for i in best
        ]
