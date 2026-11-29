"""Construye el índice: PDF -> fragmentos por artículo -> embeddings -> index/.

Uso:
    python -m rag.ingest            # construye solo si cambió algo
    python -m rag.ingest --rebuild  # fuerza la reconstrucción

Con GEMINI_API_KEY se construye el índice híbrido (vectores + BM25); sin ella, solo BM25.
"""

from __future__ import annotations

import argparse
import time
from collections import Counter

from .config import INDEX_DIR, has_gemini_key, load_catalog
from .embeddings import GeminiEmbedder
from .index import load_or_build, read_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rebuild", action="store_true", help="reconstruir aunque el índice esté al día")
    args = parser.parse_args()

    catalog = load_catalog()
    missing = [doc.file for doc in catalog if not doc.path.exists()]
    if missing:
        raise SystemExit(f"Faltan PDFs en data/docs: {', '.join(missing)}")

    embedder = GeminiEmbedder() if has_gemini_key() else None
    if embedder is None:
        print("Aviso: sin GEMINI_API_KEY se construye solo el índice léxico (BM25).")

    started = time.perf_counter()
    kb = load_or_build(embedder, catalog, INDEX_DIR, rebuild=args.rebuild)
    manifest = read_manifest(INDEX_DIR) or {}

    print(f"Índice listo en {INDEX_DIR} ({time.perf_counter() - started:.1f} s)")
    print(f"  embeddings: {manifest.get('fingerprint', {}).get('embedding_model') or 'ninguno (solo BM25)'}")
    print(f"  fragmentos: {len(kb)}  ·  dimensiones: {manifest.get('dimensions') or '-'}")
    for doc_title, count in Counter(chunk.doc_title for chunk in kb.chunks).items():
        print(f"  - {doc_title}: {count} fragmentos")


if __name__ == "__main__":
    main()
