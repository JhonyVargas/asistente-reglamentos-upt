"""Extracción de texto de los PDF y fragmentación por artículo.

Un reglamento ya viene dividido en unidades con sentido propio: los artículos.
En lugar de cortar cada N caracteres, cortamos en cada "Artículo N" y guardamos
como metadatos el título/capítulo y las páginas, para poder citar la fuente exacta.
Los artículos muy largos se parten en ventanas con solapamiento.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader

from .config import CHUNK_MAX_CHARS, CHUNK_OVERLAP_CHARS, CHUNK_TARGET_CHARS, DocInfo

# "Artículo 12", "ARTÍCULO 12°.-", "Articulo 3", "Art. 5", "Art.9" y variantes de OCR ("A rt. 6", "Alt. 8").
# Exige la "A" mayúscula para no confundir referencias en mitad de una frase ("...el artículo 34").
ARTICLE_RE = re.compile(
    r"^\s*A\s?(?:RT|rt|lt|it)(?:ÍCULO|ICULO|íCULO|ículo|iculo)?\s*\.?\s*(?:N[°º.]?\s*)?(\d{1,3})\s*[°º]?(?!\d)"
)
# Recuperación para escaneos donde el OCR perdió el "Art.": "7 Se consideran faltas leves..."
BARE_ARTICLE_RE = re.compile(r"^(\d{1,3})\s+(?:Se|Son|Los|Las|La|El|En|Para|Cuando|Toda|Todo|Cada|No)\b")
HEADING_RE = re.compile(
    r"^\s*(T(?:ÍTULO|ITULO|ítulo|itulo)|C(?:APÍTULO|APITULO|apítulo|apitulo))\s+([IVXLC]+|\d+)\b[\s.:\-–]*(.*)$"
)
DISPOSICIONES_RE = re.compile(
    r"^\s*DISPOSICI[ÓO]N(?:ES)?\s+(COMPLEMENTARIAS?|FINAL(?:ES)?|TRANSITORIAS?|DEROGATORIAS?|GENERALES|ESPEC[ÍI]FICAS)",
    re.IGNORECASE,
)
CLOSING_SECTIONS = ("COMPLEMENTARIA", "FINAL", "TRANSITORIA", "DEROGATORIA")
INDEX_LINE_RE = re.compile(r"\.{4,}|…{2,}|^\s*(?:T[ÍI]TULO|CAP[ÍI]TULO|Cap[íi]tulo)\s+[IVXLC]+\s{2,}\d+\s*$")
PAGE_NUMBER_RE = re.compile(r"^\s*(?:-\s*)?(?:p[áa]g(?:ina)?\.?\s*:?\s*)?\d{1,3}(?:\s*-)?\s*$", re.IGNORECASE)
LIST_ITEM_RE = re.compile(r"^(?:[a-zñ]\)|\d{1,2}[.)]\s|[ivx]{1,4}\)|[-•▪●]\s)", re.IGNORECASE)


@dataclass
class Chunk:
    id: str
    doc_id: str
    doc_title: str
    label: str  # "Artículo 13", "Artículo 40 (parte 2/3)", "Preámbulo", "Disposiciones Finales"
    section: str  # "Título II › Capítulo III: De los requisitos..."
    page_start: int
    page_end: int
    text: str

    @property
    def pages(self) -> str:
        if self.page_start == self.page_end:
            return f"pág. {self.page_start}"
        return f"págs. {self.page_start}-{self.page_end}"

    @property
    def citation(self) -> str:
        return f"{self.doc_title}, {self.label} ({self.pages})"

    def to_embedding_text(self) -> str:
        """Texto que se indexa: el fragmento precedido de su contexto (documento, sección y artículo)."""
        context = " | ".join(part for part in (self.doc_title, self.section, self.label) if part)
        return f"{context}\n{self.text}"


@dataclass
class _Segment:
    label: str
    section: str
    lines: list[tuple[int, str]] = field(default_factory=list)  # (página, línea)


# ---------------------------------------------------------------------------
# Extracción y limpieza
# ---------------------------------------------------------------------------


def _clean_line(line: str) -> str:
    line = unicodedata.normalize("NFC", line).replace(" ", " ")
    return re.sub(r"[ \t]+", " ", line).strip()


def extract_pages(pdf_path: Path) -> list[list[str]]:
    """Devuelve el texto de cada página como lista de líneas."""
    reader = PdfReader(str(pdf_path))
    return [[_clean_line(line) for line in (page.extract_text() or "").splitlines()] for page in reader.pages]


def _is_structural(line: str) -> bool:
    return bool(ARTICLE_RE.match(line) or HEADING_RE.match(line))


def _is_index_page(lines: list[str]) -> bool:
    nonempty = [line for line in lines if line]
    if not nonempty:
        return False
    head = " ".join(nonempty[:12]).upper()
    has_articles = any(ARTICLE_RE.match(line) for line in nonempty)
    if re.search(r"\b[ÍI]NDICE\b", head) and not has_articles:
        return True
    dotted = sum(1 for line in nonempty if INDEX_LINE_RE.search(line))
    return dotted / len(nonempty) > 0.3


def _repeat_key(line: str) -> str:
    return re.sub(r"\d+", "#", line.lower())


def remove_repeated_lines(pages: list[list[str]]) -> list[list[str]]:
    """Quita encabezados y pies de página: líneas que se repiten en muchas páginas."""
    if len(pages) < 3:
        return pages
    counts = Counter()
    for lines in pages:
        counts.update({_repeat_key(line) for line in lines if line})
    threshold = max(3, int(0.4 * len(pages)))
    repeated = {key for key, count in counts.items() if count >= threshold and len(key) <= 120}
    return [
        [line for line in lines if line and (_is_structural(line) or _repeat_key(line) not in repeated)]
        for lines in pages
    ]


def clean_pages(pages: list[list[str]]) -> list[list[str]]:
    pages = [
        []
        if _is_index_page(lines)
        else [line for line in lines if line and not INDEX_LINE_RE.search(line) and not PAGE_NUMBER_RE.match(line)]
        for lines in pages
    ]
    return remove_repeated_lines(pages)


# ---------------------------------------------------------------------------
# Segmentación por artículos
# ---------------------------------------------------------------------------


def _looks_like_heading_name(line: str) -> bool:
    letters = [c for c in line if c.isalpha()]
    if not letters or len(line) > 150 or ARTICLE_RE.match(line):
        return False
    return sum(c.isupper() for c in letters) / len(letters) > 0.8


def _section(titulo: str, capitulo: str) -> str:
    return " › ".join(part for part in (titulo, capitulo) if part)


def segment_document(pages: list[list[str]]) -> list[_Segment]:
    """Agrupa las líneas en segmentos: preámbulo, un segmento por artículo y disposiciones finales."""
    segments: list[_Segment] = []
    current = _Segment(label="Preámbulo", section="")
    titulo = capitulo = ""
    pending: str | None = None  # "T" o "C" si el nombre del título/capítulo viene en la línea siguiente
    last_article = 0
    seen_article = False

    for page_no, lines in enumerate(pages, start=1):
        for line in lines:
            if pending:
                kind, pending = pending, None
                if _looks_like_heading_name(line):
                    name = line.title() if line.isupper() else line
                    if kind == "T":
                        titulo = f"{titulo}: {name}"
                    else:
                        capitulo = f"{capitulo}: {name}"
                    continue

            heading = HEADING_RE.match(line)
            if heading and len(line) < 120:
                word, number, rest = heading.groups()
                name = f"{word.capitalize()} {number}"
                rest = rest.strip()
                if rest and not rest.isdigit():
                    name = f"{name}: {rest.title() if rest.isupper() else rest}"
                else:
                    pending = word[0].upper()
                if word[0].upper() == "T":
                    titulo, capitulo = name, ""
                else:
                    capitulo = name
                continue

            disposiciones = DISPOSICIONES_RE.match(line)
            if disposiciones and len(line) < 70:
                kind = disposiciones.group(1).upper()
                if seen_article and kind.startswith(CLOSING_SECTIONS):
                    if current.lines:
                        segments.append(current)
                    current = _Segment(label=line.title(), section="")
                else:
                    capitulo = line.title()
                continue

            article = ARTICLE_RE.match(line)
            bare = None if article or not seen_article else BARE_ARTICLE_RE.match(line)
            if article or bare:
                number = int((article or bare).group(1))
                # Los artículos van en orden: esto descarta referencias sueltas como "Art. 40 de la Ley".
                if bare:
                    in_order = number == last_article + 1
                elif not seen_article:
                    in_order = number <= 6
                else:
                    in_order = last_article < number <= last_article + 6
                if in_order:
                    if current.lines:
                        segments.append(current)
                    current = _Segment(label=f"Artículo {number}", section=_section(titulo, capitulo))
                    last_article, seen_article = number, True

            current.lines.append((page_no, line))

    if current.lines:
        segments.append(current)
    return segments


# ---------------------------------------------------------------------------
# Reconstrucción de párrafos y división de textos largos
# ---------------------------------------------------------------------------


def reflow(lines: list[str]) -> str:
    """Une las líneas cortadas por el PDF en párrafos, respetando listas y finales de oración."""
    out = ""
    for line in lines:
        if not out:
            out = line
        elif out.endswith("-") and line[:1].islower():
            out = out[:-1] + line
        elif out.endswith((".", ":", ";")) or LIST_ITEM_RE.match(line) or _is_structural(line):
            out += "\n" + line
        else:
            out += " " + line
    return out


def _units(text: str, target: int) -> list[tuple[str, str]]:
    """Divide en (unidad, separador_previo): primero por líneas, luego por oraciones y, si hace falta, por palabras."""
    units: list[tuple[str, str]] = []
    for line in text.split("\n"):
        pieces = [line] if len(line) <= target else re.split(r"(?<=[.;:])\s+", line)
        for i, piece in enumerate(pieces):
            sep = "\n" if i == 0 else " "
            while len(piece) > target:  # oración enorme: corte por palabras
                cut = piece.rfind(" ", 0, target)
                cut = cut if cut > 0 else target
                units.append((piece[:cut], sep))
                piece, sep = piece[cut:].lstrip(), " "
            if piece:
                units.append((piece, sep))
    return units


def split_long_text(
    text: str,
    max_chars: int = CHUNK_MAX_CHARS,
    target: int = CHUNK_TARGET_CHARS,
    overlap: int = CHUNK_OVERLAP_CHARS,
) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    windows: list[list[tuple[str, str]]] = []
    current: list[tuple[str, str]] = []
    size = 0
    for unit in _units(text, target):
        if current and size + len(unit[0]) > target:
            windows.append(current)
            carry: list[tuple[str, str]] = []
            carried = 0
            for prev in reversed(current):  # solapamiento: arrastra el final de la ventana anterior
                if carried + len(prev[0]) > overlap:
                    break
                carry.insert(0, prev)
                carried += len(prev[0])
            current, size = carry, carried
        current.append(unit)
        size += len(unit[0])
    if current:
        windows.append(current)
    return [_join(window) for window in windows]


def _join(window: list[tuple[str, str]]) -> str:
    return "".join(piece if i == 0 else sep + piece for i, (piece, sep) in enumerate(window))


# ---------------------------------------------------------------------------
# API pública
# ---------------------------------------------------------------------------


def segments_to_chunks(doc: DocInfo, segments: list[_Segment]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for seg_index, segment in enumerate(segments):
        text = reflow([line for _, line in segment.lines])
        if len(text) < 40:  # restos sin contenido (firmas, sellos)
            continue
        pages = [page for page, _ in segment.lines]
        pieces = split_long_text(text)
        for part, piece in enumerate(pieces, start=1):
            label = segment.label if len(pieces) == 1 else f"{segment.label} (parte {part}/{len(pieces)})"
            chunks.append(
                Chunk(
                    id=f"{doc.id}-{seg_index:03d}-{part}",
                    doc_id=doc.id,
                    doc_title=doc.short,
                    label=label,
                    section=segment.section,
                    page_start=min(pages),
                    page_end=max(pages),
                    text=piece,
                )
            )
    return chunks


def chunk_pages(doc: DocInfo, pages: list[list[str]]) -> list[Chunk]:
    return segments_to_chunks(doc, segment_document(clean_pages(pages)))


def chunk_document(doc: DocInfo) -> list[Chunk]:
    return chunk_pages(doc, extract_pages(doc.path))
