import numpy as np

from rag.index import KnowledgeBase, load_or_build
from rag.retriever import HybridRetriever
from rag.text import tokenize


def test_tokenize_normalizes_accents_plurals_and_stopwords():
    assert tokenize("¿Cuántos créditos tiene la Matrícula?") == ["credito", "matricula"]
    assert tokenize("sanciones y profesores") == ["sancion", "profesor"]


def test_hybrid_search_finds_relevant_article(small_kb, fake_embedder):
    retriever = HybridRetriever(small_kb, fake_embedder)
    hits = retriever.search("¿Qué pasa si desapruebo tres veces una asignatura?", k=3)
    assert hits[0].chunk.label == "Artículo 1"
    assert hits[0].dense_rank is not None and hits[0].sparse_rank is not None
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_document_filter(small_kb, fake_embedder):
    retriever = HybridRetriever(small_kb, fake_embedder)
    hits = retriever.search("modalidad de admisión", k=5, doc_ids={"adm"})
    assert hits and all(h.chunk.doc_id == "adm" for h in hits)


def test_multiple_queries_are_fused(small_kb, fake_embedder):
    retriever = HybridRetriever(small_kb, fake_embedder)
    hits = retriever.search(["créditos máximos", "promedio ponderado"], k=1)
    assert hits[0].chunk.label == "Artículo 2"


def test_bm25_only_when_there_are_no_vectors(small_kb):
    kb = KnowledgeBase(small_kb.chunks, None)
    hits = HybridRetriever(kb, None).search("desaprueben tres veces asignatura", k=2)
    assert hits[0].chunk.label == "Artículo 1"
    assert all(h.dense_rank is None and h.sparse_rank for h in hits)


def test_falls_back_to_bm25_when_embeddings_fail(small_kb, fake_embedder):
    from rag.embeddings import EmbeddingError

    class BrokenEmbedder:
        name = fake_embedder.name

        def embed_query(self, text):
            raise EmbeddingError("límite de uso")

    hits = HybridRetriever(small_kb, BrokenEmbedder()).search("modalidad de admisión", k=2)
    assert hits and all(h.dense_rank is None for h in hits)


def test_save_and_load_roundtrip(small_kb, tmp_path):
    small_kb.save(tmp_path, {"fingerprint": {}})
    loaded = KnowledgeBase.load(tmp_path)
    assert [c.id for c in loaded.chunks] == [c.id for c in small_kb.chunks]
    assert np.allclose(loaded.vectors, small_kb.vectors)


def test_load_or_build_rebuilds_only_when_needed(tmp_path, sample_doc, fake_embedder, monkeypatch):
    pdf = tmp_path / "demo.pdf"
    pdf.write_bytes(b"version 1")
    doc = sample_doc
    monkeypatch.setattr(type(doc), "path", property(lambda self: pdf))

    built = []

    def fake_build(catalog, embedder):
        built.append(1)
        from tests.conftest import make_chunk

        chunks = [make_chunk(1, "texto de prueba suficiente")]
        return KnowledgeBase(chunks, embedder.embed_passages([c.text for c in chunks]))

    monkeypatch.setattr("rag.index.build_knowledge_base", fake_build)
    index_dir = tmp_path / "index"
    load_or_build(fake_embedder, [doc], index_dir)
    load_or_build(fake_embedder, [doc], index_dir)  # sin cambios: se carga de disco
    assert len(built) == 1
    pdf.write_bytes(b"version 2")  # cambió el PDF: se reconstruye
    load_or_build(fake_embedder, [doc], index_dir)
    assert len(built) == 2
