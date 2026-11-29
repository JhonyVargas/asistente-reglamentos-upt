"""Configuración central. Todo lo que cambia entre entornos se lee de variables de entorno."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DOCS_DIR = DATA_DIR / "docs"
CATALOG_PATH = DATA_DIR / "catalog.json"
INDEX_DIR = Path(os.getenv("RAG_INDEX_DIR", ROOT_DIR / "index"))

# API de Gemini (plan gratuito): embeddings para la búsqueda semántica y modelo para redactar respuestas.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
EMBEDDING_DIMENSIONS = int(os.getenv("EMBEDDING_DIMENSIONS", "768"))
GENERATION_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GENERATION_TEMPERATURE = float(os.getenv("GEMINI_TEMPERATURE", "0.2"))

# Recuperación
TOP_K = int(os.getenv("RAG_TOP_K", "6"))
CHUNK_MAX_CHARS = 1800  # artículos más largos se parten en ventanas
CHUNK_TARGET_CHARS = 1200
CHUNK_OVERLAP_CHARS = 200


@dataclass(frozen=True)
class DocInfo:
    id: str
    file: str
    title: str
    short: str
    year: int
    url: str

    @property
    def path(self) -> Path:
        return DOCS_DIR / self.file


def load_catalog(path: Path = CATALOG_PATH) -> list[DocInfo]:
    with open(path, encoding="utf-8") as f:
        return [DocInfo(**entry) for entry in json.load(f)]


def has_gemini_key() -> bool:
    """True si hay una API key de Gemini (si no, la app funciona en modo búsqueda solo con BM25)."""
    return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
