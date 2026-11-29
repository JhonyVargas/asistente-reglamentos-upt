"""Pruebas sobre los PDF reales: detectan si un reglamento nuevo o actualizado se fragmenta mal."""

import pytest

from rag.chunking import chunk_document
from rag.config import INDEX_DIR, load_catalog
from rag.embeddings import GeminiEmbedder
from rag.index import KnowledgeBase, corpus_fingerprint, read_manifest

CATALOG = load_catalog()


def test_committed_index_is_up_to_date():
    """El índice se versiona en el repo para no recalcular embeddings (y gastar cuota) en cada despliegue."""
    manifest = read_manifest(INDEX_DIR)
    assert manifest, "Falta index/: ejecuta `python -m rag.ingest` con GEMINI_API_KEY y haz commit de index/"
    expected = corpus_fingerprint(CATALOG, GeminiEmbedder().name)
    assert manifest["fingerprint"] == expected, (
        "El índice está desactualizado (cambiaron los PDF, el catálogo o la fragmentación): "
        "ejecuta `python -m rag.ingest` con GEMINI_API_KEY y haz commit de index/"
    )
    kb = KnowledgeBase.load(INDEX_DIR)
    assert kb.vectors is not None and kb.vectors.shape == (manifest["num_chunks"], manifest["dimensions"])


def test_catalog_files_exist():
    assert CATALOG, "el catálogo está vacío"
    for doc in CATALOG:
        assert doc.path.exists(), f"falta {doc.file}"


@pytest.mark.parametrize("doc", CATALOG, ids=lambda d: d.id)
def test_every_document_is_split_into_articles(doc):
    chunks = chunk_document(doc)
    articles = {int(c.label.split()[1]) for c in chunks if c.label.startswith("Artículo")}
    assert len(articles) >= 15
    # Casi todos los artículos se detectan en orden (el escaneo de 2018 pierde algunos por OCR).
    assert len(articles) / max(articles) > 0.8
    for chunk in chunks:
        assert chunk.text.strip()
        assert 1 <= chunk.page_start <= chunk.page_end
        assert len(chunk.text) <= 1800
    assert len({c.id for c in chunks}) == len(chunks)
