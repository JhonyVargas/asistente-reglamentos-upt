from types import SimpleNamespace

import numpy as np
import pytest
from google.genai import errors

from rag.embeddings import EmbeddingError, GeminiEmbedder
from rag.generator import (
    SYSTEM_PROMPT,
    Answer,
    GeminiGenerator,
    answer_from_text,
    build_contents,
    build_prompt,
    cited_numbers,
)
from rag.pipeline import RAGPipeline, history_to_messages
from rag.retriever import Hit, HybridRetriever
from tests.conftest import make_chunk


def _hits(*texts):
    return [
        Hit(make_chunk(i, t), score=0.03, dense_rank=i, sparse_rank=i, similarity=0.9) for i, t in enumerate(texts, 1)
    ]


def _api_error(code, status="ERROR"):
    error_class = errors.ClientError if code < 500 else errors.ServerError
    return error_class(code, {"error": {"code": code, "message": "fallo simulado", "status": status}})


class FakeModels:
    """Imita client.models de google-genai."""

    def __init__(self, chunks=(), error=None, embed_dims=4):
        self.chunks, self.error, self.embed_dims = chunks, error, embed_dims
        self.calls = []

    def generate_content_stream(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return iter(SimpleNamespace(text=t) for t in self.chunks)

    def embed_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        values = [[float(i + 1)] * self.embed_dims for i, _ in enumerate(kwargs["contents"])]
        return SimpleNamespace(embeddings=[SimpleNamespace(values=v) for v in values])


def _client(**kwargs):
    return SimpleNamespace(models=FakeModels(**kwargs))


# --- Prompt y citas -----------------------------------------------------------


def test_build_prompt_numbers_fragments_with_provenance():
    prompt = build_prompt("¿Pregunta?", _hits("Texto uno.", "Texto dos."))
    assert "[1] Doc demo — Artículo 1 (pág. 1)\nSección: Capítulo I\nTexto uno." in prompt
    assert "[2] Doc demo — Artículo 2 (pág. 2)" in prompt
    assert prompt.endswith("Pregunta: ¿Pregunta?")


def test_build_contents_maps_roles_and_drops_leading_model_turn():
    history = [
        {"role": "assistant", "content": "hola"},
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
    ]
    contents = build_contents("¿Q?", _hits("A"), history)
    assert [c["role"] for c in contents] == ["user", "model", "user"]
    assert contents[0]["parts"] == [{"text": "q1"}]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Serás separado [2]. Luego vuelves [1][2].", [2, 1]),
        ("Ver [1, 3] y también [1; 2].", [1, 3, 2]),
        ("Fuera de rango [9] y [0] se ignoran [2].", [2]),
        ("Sin citas.", []),
    ],
)
def test_cited_numbers(text, expected):
    assert cited_numbers(text, max_number=3) == expected


def test_answer_lists_only_cited_sources():
    hits = _hits("Texto A", "Texto B", "Texto C")
    answer = answer_from_text("Según el Artículo 3, sí [3]. Además [1].", hits)
    assert [(s.number, s.hit.chunk.label) for s in answer.sources] == [(1, "Artículo 1"), (3, "Artículo 3")]
    markdown = answer.to_markdown({"demo": "https://x/demo.pdf"})
    assert "**Fuentes**" in markdown and "https://x/demo.pdf#page=3" in markdown


# --- Generador ----------------------------------------------------------------


def test_generator_streams_text_and_sends_system_prompt():
    client = _client(chunks=["Hasta 28 ", None, "créditos [1]."])
    generator = GeminiGenerator(model="gemini-test", temperature=0.2, client=client)
    events = list(generator.stream("¿Cuántos créditos?", _hits("Máximo 28 créditos.")))
    assert events[:2] == ["Hasta 28 ", "créditos [1]."]
    assert isinstance(events[-1], Answer) and events[-1].sources[0].number == 1
    call = client.models.calls[0]
    assert call["model"] == "gemini-test"
    assert call["config"].system_instruction == SYSTEM_PROMPT
    assert call["config"].temperature == 0.2
    assert call["contents"][-1]["role"] == "user"


def test_generator_reports_empty_response_as_refused():
    events = list(GeminiGenerator(client=_client(chunks=[None])).stream("¿Q?", _hits("A")))
    assert events[-1].refused and not events[-1].sources


# --- Embeddings ---------------------------------------------------------------


def test_embedder_batches_normalizes_and_uses_task_types():
    client = _client(embed_dims=4)
    embedder = GeminiEmbedder(model="emb-test", dimensions=4, client=client)
    embedder.batch_size = 2
    vectors = embedder.embed_passages(["a", "b", "c"])
    assert vectors.shape == (3, 4)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert [len(c["contents"]) for c in client.models.calls] == [2, 1]
    assert client.models.calls[0]["config"].task_type == "RETRIEVAL_DOCUMENT"
    assert client.models.calls[0]["config"].output_dimensionality == 4
    embedder.embed_query("pregunta")
    assert client.models.calls[-1]["config"].task_type == "RETRIEVAL_QUERY"


def test_embedder_wraps_api_errors_without_retrying_queries():
    client = _client(error=_api_error(429, "RESOURCE_EXHAUSTED"))
    with pytest.raises(EmbeddingError):
        GeminiEmbedder(client=client).embed_query("pregunta")
    assert len(client.models.calls) == 1


def test_embedder_retries_rate_limits_when_indexing(monkeypatch):
    monkeypatch.setattr("rag.embeddings.time.sleep", lambda s: None)
    client = _client(error=_api_error(429, "RESOURCE_EXHAUSTED"))
    embedder = GeminiEmbedder(client=client)
    with pytest.raises(EmbeddingError):
        embedder.embed_passages(["a"])
    assert len(client.models.calls) == len(embedder.retry_delays) + 1


# --- Pipeline -----------------------------------------------------------------


def test_history_to_messages_handles_gradio_formats_and_strips_sources():
    history = [
        {"role": "user", "content": [{"type": "text", "text": "¿Cuántos créditos?"}]},
        {"role": "assistant", "content": "Hasta 28 créditos [1].\n\n---\n**Fuentes**\n1. Artículo 10"},
    ]
    assert history_to_messages(history) == [
        {"role": "user", "content": "¿Cuántos créditos?"},
        {"role": "assistant", "content": "Hasta 28 créditos [1]."},
    ]


@pytest.mark.parametrize("error, expected", [(_api_error(429), "límite gratuito"), (ConnectionError(), "conectarme")])
def test_pipeline_falls_back_to_search_mode_on_errors(small_kb, fake_embedder, sample_doc, error, expected):
    generator = GeminiGenerator(client=_client(error=error))
    pipeline = RAGPipeline(HybridRetriever(small_kb, fake_embedder), generator, [sample_doc])
    markdown, hits = list(pipeline.answer_stream("¿Qué pasa si desapruebo tres veces?"))[-1]
    assert expected in markdown and "modo búsqueda" in markdown and "**Fuentes**" in markdown
    assert hits[0].chunk.label == "Artículo 1"


def test_pipeline_without_api_key_uses_search_mode(small_kb, sample_doc):
    pipeline = RAGPipeline(HybridRetriever(small_kb, None), None, [sample_doc])
    markdown, hits = list(pipeline.answer_stream("deberes de los estudiantes"))[-1]
    assert markdown.startswith("**Modo búsqueda**")
    assert hits and all(h.dense_rank is None for h in hits)
