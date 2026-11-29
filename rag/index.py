"""Base de conocimiento: fragmentos + índice vectorial (FAISS) + índice léxico (BM25).

El índice se guarda en disco (index/) junto con un "manifest" que registra el modelo de
embeddings y el hash de cada PDF. Si algo cambia, se reconstruye automáticamente.
Sin modelo de embeddings (sin API key) se construye solo el índice léxico.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk, chunk_document
from .config import INDEX_DIR, DocInfo, load_catalog
from .embeddings import Embedder
from .text import tokenize

MANIFEST_FILE = "manifest.json"
CHUNKS_FILE = "chunks.json"
VECTORS_FILE = "vectors.npy"


class KnowledgeBase:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray | None):
        if vectors is not None and len(chunks) != len(vectors):
            raise ValueError("Cada fragmento necesita exactamente un vector")
        self.chunks = chunks
        self.vectors = None if vectors is None else np.ascontiguousarray(vectors, dtype="float32")
        self.vector_index = None
        if self.vectors is not None:
            # IndexFlatIP: búsqueda exacta por producto interno (= coseno, porque los vectores están normalizados).
            self.vector_index = faiss.IndexFlatIP(self.vectors.shape[1])
            self.vector_index.add(self.vectors)
        self.bm25 = BM25Okapi([tokenize(chunk.to_embedding_text()) for chunk in chunks])

    def __len__(self) -> int:
        return len(self.chunks)

    def save(self, directory: Path, manifest: dict) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        vectors_path = directory / VECTORS_FILE
        if self.vectors is not None:
            np.save(vectors_path, self.vectors)
        elif vectors_path.exists():
            vectors_path.unlink()
        with open(directory / CHUNKS_FILE, "w", encoding="utf-8") as f:
            json.dump([asdict(chunk) for chunk in self.chunks], f, ensure_ascii=False, indent=1)
        with open(directory / MANIFEST_FILE, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, directory: Path) -> KnowledgeBase:
        with open(directory / CHUNKS_FILE, encoding="utf-8") as f:
            chunks = [Chunk(**entry) for entry in json.load(f)]
        vectors_path = directory / VECTORS_FILE
        return cls(chunks, np.load(vectors_path) if vectors_path.exists() else None)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _chunker_version() -> str:
    """Hash del código que fragmenta: si cambia la forma de cortar, hay que recalcular los embeddings.
    Se normalizan los saltos de línea para obtener el mismo hash en Windows (CRLF) y en Linux (LF)."""
    source = (Path(__file__).parent / "chunking.py").read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(source).hexdigest()[:16]


def corpus_fingerprint(catalog: list[DocInfo], embedder_name: str | None) -> dict:
    return {
        "embedding_model": embedder_name,
        "chunker": _chunker_version(),
        "documents": {doc.file: _sha256(doc.path) for doc in catalog},
    }


def build_knowledge_base(catalog: list[DocInfo], embedder: Embedder | None) -> KnowledgeBase:
    chunks = [chunk for doc in catalog for chunk in chunk_document(doc)]
    vectors = embedder.embed_passages([chunk.to_embedding_text() for chunk in chunks]) if embedder else None
    return KnowledgeBase(chunks, vectors)


def read_manifest(directory: Path = INDEX_DIR) -> dict | None:
    path = directory / MANIFEST_FILE
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_or_build(
    embedder: Embedder | None,
    catalog: list[DocInfo] | None = None,
    directory: Path = INDEX_DIR,
    rebuild: bool = False,
) -> KnowledgeBase:
    catalog = catalog or load_catalog()
    fingerprint = corpus_fingerprint(catalog, embedder.name if embedder else None)
    manifest = read_manifest(directory)
    if not rebuild and manifest and manifest.get("fingerprint") == fingerprint:
        return KnowledgeBase.load(directory)

    started = time.perf_counter()
    kb = build_knowledge_base(catalog, embedder)
    kb.save(
        directory,
        {
            "fingerprint": fingerprint,
            "num_chunks": len(kb),
            "dimensions": None if kb.vectors is None else int(kb.vectors.shape[1]),
            "build_seconds": round(time.perf_counter() - started, 1),
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )
    return kb
