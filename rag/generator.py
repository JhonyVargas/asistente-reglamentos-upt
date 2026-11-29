"""Generación de la respuesta con Gemini, citando los artículos recuperados.

Los fragmentos recuperados se numeran en el prompt ([1], [2]...) y se le pide al modelo
que escriba el número del fragmento después de cada afirmación. Luego se leen esos
números de la respuesta para listar las fuentes realmente usadas.
Si no hay API key, la app funciona en "modo búsqueda" y muestra los artículos más
relevantes sin redactar una respuesta.
"""

from __future__ import annotations

import re
import textwrap
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

from .config import GENERATION_MODEL, GENERATION_TEMPERATURE
from .retriever import Hit

SYSTEM_PROMPT = """\
Eres el asistente de un proyecto académico estudiantil (no oficial) que responde dudas sobre la \
normativa de la Universidad Privada de Tacna (UPT). En cada consulta recibes fragmentos numerados \
de los reglamentos de la UPT recuperados por un buscador; son tu única fuente.

Cómo responder:
- Basa cada afirmación en los fragmentos y, justo después, escribe entre corchetes el número del \
fragmento que la respalda, por ejemplo [2] o [1][3]. Usa solo números de fragmentos que recibiste.
- Si los fragmentos no contienen la respuesta, dilo con claridad y sugiere a qué oficina acudir (por \
ejemplo, la Facultad o la Oficina de Gestión de Procesos Académicos y Docencia), sin completar con \
conocimiento general.
- Nombra el reglamento y el artículo dentro de la respuesta (por ejemplo, "según el Artículo 13 del \
Reglamento de Matrícula").
- Si dos reglamentos dicen cosas distintas, señálalo y da prioridad al más reciente; el año figura en \
el título de cada fragmento.
- Algunos fragmentos vienen de un escaneo con errores de OCR: interpreta por el contexto las palabras \
partidas o mal reconocidas, sin reproducir los errores.
- Escribe en español claro y breve: primero la respuesta directa en una o dos oraciones; luego, si \
hacen falta, requisitos, plazos o excepciones en una lista corta.
- Si la consulta trata de algo con consecuencias (separación, sanciones, pagos, titulación), recuerda \
verificarlo con la universidad, porque los reglamentos pueden haberse actualizado."""

# [2], [1, 3], [1; 3], [1 y 3]
CITATION_RE = re.compile(r"\[(\d+(?:\s*(?:,|;|y)\s*\d+)*)\]")


@dataclass
class Source:
    number: int
    hit: Hit
    quotes: list[str] = field(default_factory=list)


@dataclass
class Answer:
    text: str  # respuesta con marcadores [1], [2]...
    sources: list[Source]
    refused: bool = False
    mode: str = "llm"  # "llm" o "busqueda"

    def to_markdown(self, doc_urls: dict[str, str] | None = None) -> str:
        if not self.sources:
            return self.text
        doc_urls = doc_urls or {}
        lines = [self.text, "", "---", "**Fuentes**", ""]
        for source in self.sources:
            chunk = source.hit.chunk
            url = doc_urls.get(chunk.doc_id)
            link = f" · [Abrir PDF ↗]({url}#page={chunk.page_start})" if url else ""
            lines.append(f"**[{source.number}]** {chunk.doc_title} · **{chunk.label}** · {chunk.pages}{link}")
            for quote in source.quotes[:3]:
                lines.append(f"> {textwrap.shorten(quote, 280, placeholder=' …')}")
            lines.append("")
        return "\n".join(lines).rstrip()


def build_prompt(question: str, hits: Sequence[Hit]) -> str:
    """Fragmentos numerados con su procedencia + la pregunta."""
    blocks = []
    for number, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        header = f"[{number}] {chunk.doc_title} — {chunk.label} ({chunk.pages})"
        if chunk.section:
            header += f"\nSección: {chunk.section}"
        blocks.append(f"{header}\n{chunk.text}")
    return "Fragmentos de los reglamentos:\n\n" + "\n\n".join(blocks) + f"\n\nPregunta: {question}"


def build_contents(question: str, hits: Sequence[Hit], history: Sequence[dict] = ()) -> list[dict]:
    """Historial previo (solo texto) + la pregunta actual con sus fragmentos, en el formato de Gemini."""
    contents = [
        {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
        for m in history
        if m.get("content")
    ]
    while contents and contents[0]["role"] != "user":  # la conversación debe empezar con el usuario
        contents.pop(0)
    contents.append({"role": "user", "parts": [{"text": build_prompt(question, hits)}]})
    return contents


def cited_numbers(text: str, max_number: int) -> list[int]:
    numbers: list[int] = []
    for match in CITATION_RE.finditer(text):
        for value in re.findall(r"\d+", match.group(1)):
            number = int(value)
            if 1 <= number <= max_number and number not in numbers:
                numbers.append(number)
    return numbers


def answer_from_text(text: str, hits: Sequence[Hit]) -> Answer:
    """Lista como fuentes solo los fragmentos que el modelo citó."""
    numbers = sorted(cited_numbers(text, len(hits)))
    sources = [Source(number=n, hit=hits[n - 1], quotes=[hits[n - 1].chunk.text]) for n in numbers]
    return Answer(text=text.strip(), sources=sources)


def extractive_answer(hits: Sequence[Hit], reason: str | None = None, max_sources: int = 3) -> Answer:
    """Respuesta sin modelo de lenguaje: muestra los artículos más relevantes tal cual."""
    if not hits:
        return Answer(text="No encontré artículos relacionados con tu pregunta.", sources=[], mode="busqueda")
    intro = reason or "**Modo búsqueda**: no hay una API key de Gemini configurada."
    text = f"{intro} Estos son los artículos más relevantes para tu pregunta:"
    sources = [Source(number=i, hit=hit, quotes=[hit.chunk.text]) for i, hit in enumerate(hits[:max_sources], start=1)]
    return Answer(text=text, sources=sources, mode="busqueda")


class GeminiGenerator:
    def __init__(self, model: str = GENERATION_MODEL, temperature: float = GENERATION_TEMPERATURE, client=None):
        self.model = model
        self.temperature = temperature
        self._client = client

    @property
    def client(self):
        if self._client is None:
            from google import genai

            self._client = genai.Client()  # lee GEMINI_API_KEY del entorno
        return self._client

    def stream(self, question: str, hits: Sequence[Hit], history: Sequence[dict] = ()) -> Iterator[str | Answer]:
        """Emite fragmentos de texto a medida que llegan y, al final, la respuesta completa (Answer)."""
        from google.genai import types

        config = types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=self.temperature)
        text = ""
        for chunk in self.client.models.generate_content_stream(
            model=self.model, contents=build_contents(question, hits, history), config=config
        ):
            piece = chunk.text  # None si el fragmento no trae texto
            if piece:
                text += piece
                yield piece
        if text.strip():
            yield answer_from_text(text, hits)
        else:  # respuesta vacía: el modelo la bloqueó con sus filtros de seguridad
            message = "No obtuve una respuesta del modelo. Prueba reformulando la pregunta sobre la normativa UPT."
            yield Answer(text=message, sources=[], refused=True)
