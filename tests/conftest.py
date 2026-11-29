from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.chunking import Chunk  # noqa: E402
from rag.config import DocInfo  # noqa: E402
from rag.index import KnowledgeBase  # noqa: E402
from rag.text import tokenize  # noqa: E402


class FakeEmbedder:
    """Embeddings deterministas (bolsa de palabras con hashing): sin descargar modelos en las pruebas."""

    name = "fake-embedder"
    dim = 128

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype="float32")
        for token in tokenize(text):
            vector[int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim] += 1
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vector(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def sample_doc() -> DocInfo:
    return DocInfo(
        id="demo",
        file="demo.pdf",
        title="Reglamento de Prueba",
        short="Prueba (2024)",
        year=2024,
        url="https://x/demo.pdf",
    )


def make_chunk(i: int, text: str, doc_id: str = "demo", label: str | None = None) -> Chunk:
    return Chunk(
        id=f"{doc_id}-{i}",
        doc_id=doc_id,
        doc_title=f"Doc {doc_id}",
        label=label or f"Artículo {i}",
        section="Capítulo I",
        page_start=i,
        page_end=i,
        text=text,
    )


@pytest.fixture
def small_kb(fake_embedder) -> KnowledgeBase:
    chunks = [
        make_chunk(1, "Cuando desaprueben hasta tres veces una misma asignatura serán separados por un año."),
        make_chunk(2, "El estudiante podrá matricularse en un máximo de 28 créditos con promedio ponderado de 13."),
        make_chunk(3, "Son deberes de los estudiantes respetar la Constitución y cumplir los reglamentos."),
        make_chunk(4, "La modalidad de admisión por examen ordinario se realiza dos veces al año.", doc_id="adm"),
        make_chunk(5, "La comisión de admisión está integrada por tres miembros.", doc_id="adm"),
    ]
    vectors = fake_embedder.embed_passages([c.to_embedding_text() for c in chunks])
    return KnowledgeBase(chunks, vectors)
