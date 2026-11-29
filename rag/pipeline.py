"""Orquestación del flujo RAG: pregunta -> recuperación -> generación -> respuesta con fuentes."""

from __future__ import annotations

import logging
import textwrap
from collections.abc import Iterator, Sequence

import anthropic

from .config import TOP_K, DocInfo, has_llm_credentials, load_catalog
from .embeddings import Embedder, SentenceTransformerEmbedder
from .generator import Answer, ClaudeGenerator, extractive_answer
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
    """Convierte el historial del chat en mensajes de texto para Claude (sin la sección de fuentes)."""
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


def _error_reason(exc: Exception) -> str:
    if isinstance(exc, anthropic.AuthenticationError):
        return "⚠️ La API key de Claude no es válida; respondo en **modo búsqueda**."
    if isinstance(exc, anthropic.RateLimitError):
        return "⚠️ Se alcanzó el límite de uso de la API de Claude; respondo en **modo búsqueda**."
    if isinstance(exc, anthropic.APIStatusError):
        return f"⚠️ La API de Claude respondió con un error ({exc.status_code}); respondo en **modo búsqueda**."
    return "⚠️ No pude conectarme con la API de Claude; respondo en **modo búsqueda**."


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
    def __init__(self, retriever: HybridRetriever, generator: ClaudeGenerator | None, catalog: list[DocInfo]):
        self.retriever = retriever
        self.generator = generator
        self.catalog = catalog
        self.doc_urls = {doc.id: doc.url for doc in catalog}

    @classmethod
    def from_env(cls, embedder: Embedder | None = None) -> RAGPipeline:
        catalog = load_catalog()
        embedder = embedder or SentenceTransformerEmbedder()
        kb = load_or_build(embedder, catalog)
        generator = ClaudeGenerator() if has_llm_credentials() else None
        return cls(HybridRetriever(kb, embedder), generator, catalog)

    @property
    def mode_description(self) -> str:
        if self.generator:
            return f"🟢 **Modo completo**: búsqueda híbrida + Claude (`{self.generator.model}`)"
        return "🟡 **Modo búsqueda**: sin `ANTHROPIC_API_KEY`, muestro los artículos relevantes sin redactar respuesta"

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
        except anthropic.APIStatusError as exc:  # 4xx/5xx: clave inválida, límite de uso, error del servidor
            log.warning("Error de la API de Claude (%s): %s", exc.status_code, exc)
            yield extractive_answer(hits, reason=_error_reason(exc)).to_markdown(self.doc_urls), hits
        except anthropic.APIConnectionError as exc:  # sin red o tiempo de espera agotado
            log.warning("Sin conexión con la API de Claude: %s", exc)
            yield extractive_answer(hits, reason=_error_reason(exc)).to_markdown(self.doc_urls), hits
