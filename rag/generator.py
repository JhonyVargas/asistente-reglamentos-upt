"""Generación de la respuesta con Claude, citando los artículos recuperados.

Cada fragmento recuperado se envía como un bloque "document" con citas activadas.
Claude devuelve su respuesta en bloques de texto que indican qué frase exacta de
qué fragmento respalda cada afirmación; con eso armamos las referencias [1], [2]...
Si no hay API key, la app funciona en "modo búsqueda" y muestra los artículos más
relevantes sin redactar una respuesta.
"""

from __future__ import annotations

import textwrap
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

import anthropic

from .config import CLAUDE_EFFORT, CLAUDE_MAX_TOKENS, CLAUDE_MODEL
from .retriever import Hit

SYSTEM_PROMPT = """\
Eres el asistente de un proyecto académico estudiantil (no oficial) que responde dudas sobre la \
normativa de la Universidad Privada de Tacna (UPT). En cada consulta recibes fragmentos de los \
reglamentos de la UPT recuperados por un buscador; son tu única fuente.

Cómo responder:
- Basa cada afirmación en los fragmentos y cítalos. Si no contienen la respuesta, dilo con claridad \
y sugiere a qué oficina acudir (por ejemplo, la Facultad o la Oficina de Gestión de Procesos \
Académicos y Docencia), sin completar con conocimiento general.
- Nombra el reglamento y el artículo dentro de la respuesta (por ejemplo, "según el Artículo 13 del \
Reglamento de Matrícula").
- Si dos reglamentos dicen cosas distintas, señálalo y da prioridad al más reciente; el año figura \
en el título de cada fragmento.
- Algunos fragmentos vienen de un escaneo con errores de OCR: interpreta por el contexto las \
palabras partidas o mal reconocidas, sin reproducir los errores.
- Escribe en español claro y breve: primero la respuesta directa en una o dos oraciones; luego, si \
hacen falta, requisitos, plazos o excepciones en una lista corta.
- Si la consulta trata de algo con consecuencias (separación, sanciones, pagos, titulación), \
recuerda verificarlo con la universidad, porque los reglamentos pueden haberse actualizado."""

# Si el modelo declina una consulta, la API la reintenta con el modelo de respaldo recomendado.
FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class Source:
    number: int
    hit: Hit
    quotes: list[str] = field(default_factory=list)


@dataclass
class Answer:
    text: str  # respuesta con marcadores [1], [2]...
    sources: list[Source]
    model: str | None = None
    refused: bool = False
    mode: str = "llm"  # "llm" o "busqueda"

    def to_markdown(self, doc_urls: dict[str, str] | None = None) -> str:
        if not self.sources:
            return self.text
        doc_urls = doc_urls or {}
        lines = [self.text, "", "---", "**Fuentes**"]
        for source in self.sources:
            chunk = source.hit.chunk
            url = doc_urls.get(chunk.doc_id)
            link = f" · [ver PDF]({url}#page={chunk.page_start})" if url else ""
            lines.append(f"{source.number}. **{chunk.doc_title} — {chunk.label}** ({chunk.pages}){link}")
            for quote in source.quotes[:3]:
                lines.append(f"   > {textwrap.shorten(quote, 400, placeholder=' …')}")
        return "\n".join(lines)


def build_documents(hits: Sequence[Hit]) -> list[dict]:
    """Convierte los fragmentos recuperados en bloques "document" citables."""
    documents = []
    for hit in hits:
        chunk = hit.chunk
        context = " · ".join(part for part in (chunk.section, chunk.pages) if part)
        documents.append(
            {
                "type": "document",
                "source": {"type": "text", "media_type": "text/plain", "data": chunk.text},
                "title": f"{chunk.doc_title} — {chunk.label}",
                "context": context,
                "citations": {"enabled": True},
            }
        )
    return documents


def build_messages(question: str, hits: Sequence[Hit], history: Sequence[dict] = ()) -> list[dict]:
    """Historial previo (solo texto) + la pregunta actual con sus documentos."""
    messages = [dict(m) for m in history if m.get("content")]
    while messages and messages[0]["role"] != "user":  # la conversación debe empezar con el usuario
        messages.pop(0)
    content = [*build_documents(hits), {"type": "text", "text": f"Pregunta: {question}"}]
    messages.append({"role": "user", "content": content})
    return messages


def answer_from_message(message, hits: Sequence[Hit]) -> Answer:
    """Arma la respuesta final con marcadores de cita a partir del mensaje completo de Claude."""
    if message.stop_reason == "refusal":
        return Answer(
            text="No puedo responder esa consulta. Prueba reformulándola sobre la normativa académica de la UPT.",
            sources=[],
            model=message.model,
            refused=True,
        )

    sources: dict[int, Source] = {}
    parts: list[str] = []
    for block in message.content:
        if block.type != "text":  # bloques de razonamiento o de cambio de modelo
            continue
        parts.append(block.text)
        markers: list[int] = []
        for citation in block.citations or []:
            index = getattr(citation, "document_index", None)
            if index is None or not 0 <= index < len(hits):
                continue
            source = sources.setdefault(index, Source(number=len(sources) + 1, hit=hits[index]))
            quote = (getattr(citation, "cited_text", "") or "").strip()
            if quote and quote not in source.quotes:
                source.quotes.append(quote)
            if source.number not in markers:
                markers.append(source.number)
        if markers:
            parts.append("".join(f"[{n}]" for n in markers))

    text = "".join(parts).strip() or "No obtuve una respuesta. Intenta de nuevo."
    return Answer(text=text, sources=sorted(sources.values(), key=lambda s: s.number), model=message.model)


def extractive_answer(hits: Sequence[Hit], reason: str | None = None, max_sources: int = 3) -> Answer:
    """Respuesta sin modelo de lenguaje: muestra los artículos más relevantes tal cual."""
    if not hits:
        return Answer(text="No encontré artículos relacionados con tu pregunta.", sources=[], mode="busqueda")
    intro = reason or "**Modo búsqueda**: no hay una API key de Claude configurada."
    text = f"{intro} Estos son los artículos más relevantes para tu pregunta:"
    sources = [Source(number=i, hit=hit, quotes=[hit.chunk.text]) for i, hit in enumerate(hits[:max_sources], start=1)]
    return Answer(text=text, sources=sources, mode="busqueda")


class ClaudeGenerator:
    def __init__(
        self,
        model: str = CLAUDE_MODEL,
        effort: str = CLAUDE_EFFORT,
        max_tokens: int = CLAUDE_MAX_TOKENS,
        use_fallbacks: bool = True,
        client: anthropic.Anthropic | None = None,
    ):
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.use_fallbacks = use_fallbacks
        self.client = client or anthropic.Anthropic()

    def stream(self, question: str, hits: Sequence[Hit], history: Sequence[dict] = ()) -> Iterator[str | Answer]:
        """Emite fragmentos de texto a medida que llegan y, al final, la respuesta completa (Answer)."""
        extra = {"betas": [FALLBACK_BETA], "fallbacks": "default"} if self.use_fallbacks else {}
        with self.client.beta.messages.stream(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=build_messages(question, hits, history),
            output_config={"effort": self.effort},
            **extra,
        ) as stream:
            yield from stream.text_stream
            final = stream.get_final_message()
        yield answer_from_message(final, hits)
