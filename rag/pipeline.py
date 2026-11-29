"""Orquestación del flujo RAG: pregunta -> recuperación -> generación -> respuesta con fuentes."""

from __future__ import annotations

import logging
import textwrap
from collections.abc import Iterator, Sequence

from google.genai import errors as genai_errors

from .config import TOP_K, DocInfo, has_gemini_key, load_catalog
from .embeddings import GeminiEmbedder
from .generator import Answer, GeminiGenerator, extractive_answer
from .index import load_or_build
from .retriever import Hit, HybridRetriever

log = logging.getLogger(__name__)

SOURCES_SEPARATOR = "\n\n---\n**Fuentes**"


def message_text(content) -> str:
    """Gradio puede entregar el contenido de un mensaje como texto o como lista de partes."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return str(content.get("text") or content.get("value") or "")
    if isinstance(content, (list, tuple)):
        return " ".join(filter(None, (message_text(part) for part in content)))
    return ""


def history_to_messages(history: Sequence, max_turns: int = 3) -> list[dict]:
    """Convierte el historial del chat en mensajes de texto para el modelo (sin la sección de fuentes)."""
    messages = []
    for message in history or []:
        role = message.get("role") if isinstance(message, dict) else getattr(message, "role", None)
        content = message.get("content") if isinstance(message, dict) else getattr(message, "content", None)
        if role not in ("user", "assistant"):
            continue
        text = message_text(content).split(SOURCES_SEPARATOR)[0].strip()
        if text:
            messages.append({"role": role, "content": text})
    return messages[-2 * max_turns :]


def _api_error_reason(exc: genai_errors.APIError) -> str:
    if exc.code == 429:
        return "⚠️ Se alcanzó el límite gratuito de la API de Gemini; respondo en **modo búsqueda**."
    if exc.code in (400, 401, 403):
        return f"⚠️ Gemini rechazó la solicitud ({exc.code}: ¿API key inválida?); respondo en **modo búsqueda**."
    return f"⚠️ La API de Gemini respondió con un error ({exc.code}); respondo en **modo búsqueda**."


def render_hits(hits: Sequence[Hit]) -> str:
    """Tabla con lo que recuperó el buscador: útil para entender (y explicar) cómo se obtuvo la respuesta."""
    if not hits:
        return "_Todavía no hay búsquedas._"
    rows = [
        "| # | Documento | Fragmento | Págs. | RRF | Semántica | BM25 |",
        "|---|---|---|---|---|---|---|",
    ]
    for i, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        dense = f"#{hit.dense_rank} ({hit.similarity:.2f})" if hit.dense_rank else "—"
        sparse = f"#{hit.sparse_rank}" if hit.sparse_rank else "—"
        rows.append(
            f"| {i} | {chunk.doc_title} | {chunk.label} | {chunk.pages} | {hit.score:.4f} | {dense} | {sparse} |"
        )
    previews = []
    for i, hit in enumerate(hits, start=1):
        preview = textwrap.shorten(hit.chunk.text, 500, placeholder=" …")
        previews.append(f"**{i}. {hit.chunk.doc_title} — {hit.chunk.label}**\n\n> {preview}")
    return "\n".join(rows) + "\n\n" + "\n\n".join(previews)


class RAGPipeline:
    def __init__(self, retriever: HybridRetriever, generator: GeminiGenerator | None, catalog: list[DocInfo]):
        self.retriever = retriever
        self.generator = generator
        self.catalog = catalog
        self.doc_urls = {doc.id: doc.url for doc in catalog}

    @classmethod
    def from_env(cls) -> RAGPipeline:
        catalog = load_catalog()
        if has_gemini_key():
            embedder, generator = GeminiEmbedder(), GeminiGenerator()
        else:  # sin API key: solo búsqueda léxica (BM25), sin redactar respuestas
            embedder, generator = None, None
        kb = load_or_build(embedder, catalog)
        return cls(HybridRetriever(kb, embedder), generator, catalog)

    @property
    def status_label(self) -> str:
        """Texto corto para el indicador de estado de la interfaz."""
        return "En línea · Gemini" if self.generator else "Modo búsqueda"

    @property
    def mode_description(self) -> str:
        if self.generator:
            return f"🟢 **Modo completo**: búsqueda híbrida + Gemini (`{self.generator.model}`)"
        return (
            "🟡 **Modo búsqueda**: sin `GEMINI_API_KEY`, busco por palabras clave (BM25) "
            "y muestro los artículos relevantes sin redactar respuesta"
        )

    def retrieve(
        self, question: str, history_messages: Sequence[dict] = (), doc_ids: set[str] | None = None
    ) -> list[Hit]:
        # Para preguntas de seguimiento ("¿y si es la cuarta vez?") se busca también con la pregunta anterior.
        queries = [question]
        previous = [m["content"] for m in history_messages if m["role"] == "user"]
        if previous:
            queries.append(f"{previous[-1]} {question}")
        return self.retriever.search(queries, k=TOP_K, doc_ids=doc_ids)

    def answer_stream(
        self, question: str, history: Sequence = (), doc_ids: set[str] | None = None
    ) -> Iterator[tuple[str, list[Hit]]]:
        """Emite (respuesta_en_markdown_hasta_ahora, fragmentos_recuperados)."""
        history_messages = history_to_messages(history)
        hits = self.retrieve(question, history_messages, doc_ids)
        if self.generator is None or not hits:
            yield extractive_answer(hits).to_markdown(self.doc_urls), hits
            return

        partial = ""
        try:
            for event in self.generator.stream(question, hits, history_messages):
                if isinstance(event, Answer):
                    yield event.to_markdown(self.doc_urls), hits
                else:
                    partial += event
                    yield partial, hits
        except genai_errors.APIError as exc:  # 4xx/5xx: límite gratuito, clave inválida, error del servidor
            log.warning("Error de la API de Gemini (%s): %s", exc.code, exc.message)
            yield extractive_answer(hits, reason=_api_error_reason(exc)).to_markdown(self.doc_urls), hits
        except Exception:  # sin red, DNS, tiempo de espera: la app no debe caerse por esto
            log.exception("No se pudo contactar a la API de Gemini")
            reason = "⚠️ No pude conectarme con la API de Gemini; respondo en **modo búsqueda**."
            yield extractive_answer(hits, reason=reason).to_markdown(self.doc_urls), hits
