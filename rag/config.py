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

# Modelo de embeddings multilingüe (español incluido) que corre bien en CPU.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")

# Modelo de lenguaje (Claude). Se puede cambiar sin tocar código.
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
CLAUDE_EFFORT = os.getenv("CLAUDE_EFFORT", "medium")  # low | medium | high | xhigh | max
CLAUDE_MAX_TOKENS = int(os.getenv("CLAUDE_MAX_TOKENS", "64000"))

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


def has_llm_credentials() -> bool:
    """True si hay credenciales para llamar a Claude (si no, la app funciona en modo solo-búsqueda)."""
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))
