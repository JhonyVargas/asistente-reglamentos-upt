from types import SimpleNamespace

import anthropic
import httpx2

from rag.generator import FALLBACK_BETA, SYSTEM_PROMPT, Answer, ClaudeGenerator, answer_from_message, build_messages
from rag.pipeline import RAGPipeline, history_to_messages
from rag.retriever import Hit, HybridRetriever
from tests.conftest import make_chunk


def _hits(*texts):
    return [
        Hit(make_chunk(i, t), score=0.03, dense_rank=i, sparse_rank=i, similarity=0.9) for i, t in enumerate(texts, 1)
    ]


def _text(text, citations=None):
    return SimpleNamespace(type="text", text=text, citations=citations)


def _cite(index, quote):
    return SimpleNamespace(type="char_location", document_index=index, cited_text=quote)


def _message(content, stop_reason="end_turn"):
    return SimpleNamespace(content=content, stop_reason=stop_reason, model="claude-opus-5-5")


class FakeStream:
    def __init__(self, deltas, final):
        self.text_stream = iter(deltas)
        self._final = final

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self._final


class FakeClient:
    def __init__(self, stream=None, error=None):
        self.calls = []
        self._stream, self._error = stream, error
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._open))

    def _open(self, **kwargs):
        self.calls.append(kwargs)
        if self._error:
            raise self._error
        return self._stream


def test_build_messages_sends_citable_documents_and_history():
    hits = _hits("Texto del artículo uno.", "Texto del artículo dos.")
    history = [
        {"role": "assistant", "content": "hola"},
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
    ]
    messages = build_messages("¿Pregunta?", hits, history)
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]  # descarta el assistant inicial
    documents = messages[-1]["content"][:-1]
    assert len(documents) == 2
    assert documents[0]["citations"] == {"enabled": True}
    assert documents[0]["source"] == {"type": "text", "media_type": "text/plain", "data": "Texto del artículo uno."}
    assert documents[0]["title"] == "Doc demo — Artículo 1"
    assert messages[-1]["content"][-1] == {"type": "text", "text": "Pregunta: ¿Pregunta?"}


def test_answer_from_message_numbers_sources_by_first_citation():
    hits = _hits("A", "B", "C")
    message = _message(
        [
            SimpleNamespace(type="thinking", thinking=""),
            _text("Según el reglamento, "),
            _text("serás separado por un año", [_cite(2, "separados por un año")]),
            _text(
                " y luego podrás volver", [_cite(0, "matricularse por cuarta vez"), _cite(2, "separados por un año")]
            ),
            _text("."),
        ]
    )
    answer = answer_from_message(message, hits)
    assert answer.text == "Según el reglamento, serás separado por un año[1] y luego podrás volver[2][1]."
    assert [(s.number, s.hit.chunk.label, s.quotes) for s in answer.sources] == [
        (1, "Artículo 3", ["separados por un año"]),
        (2, "Artículo 1", ["matricularse por cuarta vez"]),
    ]
    markdown = answer.to_markdown({"demo": "https://x/demo.pdf"})
    assert "**Fuentes**" in markdown and "https://x/demo.pdf#page=3" in markdown


def test_refusal_is_reported_without_sources():
    answer = answer_from_message(_message([], stop_reason="refusal"), _hits("A"))
    assert answer.refused and not answer.sources


def test_generator_streams_and_requests_fallbacks_and_effort():
    final = _message([_text("Respuesta", [_cite(0, "cita")])])
    client = FakeClient(stream=FakeStream(["Resp", "uesta"], final))
    events = list(ClaudeGenerator(model="claude-opus-5-5", effort="medium", client=client).stream("¿Q?", _hits("A")))
    assert events[:2] == ["Resp", "uesta"]
    assert isinstance(events[-1], Answer) and events[-1].text == "Respuesta[1]"
    call = client.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["system"] == SYSTEM_PROMPT
    assert call["output_config"] == {"effort": "medium"}
    assert call["fallbacks"] == "default" and call["betas"] == [FALLBACK_BETA]


def test_history_to_messages_handles_gradio_formats_and_strips_sources():
    history = [
        {"role": "user", "content": [{"type": "text", "text": "¿Cuántos créditos?"}]},
        {"role": "assistant", "content": "Hasta 28 créditos[1].\n\n---\n**Fuentes**\n1. Artículo 10"},
    ]
    assert history_to_messages(history) == [
        {"role": "user", "content": "¿Cuántos créditos?"},
        {"role": "assistant", "content": "Hasta 28 créditos[1]."},
    ]


def test_pipeline_falls_back_to_search_mode_on_api_errors(small_kb, fake_embedder, sample_doc):
    error = anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))
    generator = ClaudeGenerator(client=FakeClient(error=error))
    pipeline = RAGPipeline(HybridRetriever(small_kb, fake_embedder), generator, [sample_doc])
    outputs = list(pipeline.answer_stream("¿Qué pasa si desapruebo tres veces?"))
    markdown, hits = outputs[-1]
    assert "modo búsqueda" in markdown and "**Fuentes**" in markdown
    assert hits[0].chunk.label == "Artículo 1"


def test_pipeline_without_api_key_uses_search_mode(small_kb, fake_embedder, sample_doc):
    pipeline = RAGPipeline(HybridRetriever(small_kb, fake_embedder), None, [sample_doc])
    markdown, _ = list(pipeline.answer_stream("deberes de los estudiantes"))[-1]
    assert markdown.startswith("**Modo búsqueda**")
