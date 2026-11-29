"""Construye el índice: PDF -> fragmentos por artículo -> embeddings -> index/.

Uso:
    python -m rag.ingest            # construye solo si cambió algo
    python -m rag.ingest --rebuild  # fuerza la reconstrucción
"""

from __future__ import annotations

import argparse
import time
from collections import Counter

from .config import INDEX_DIR, load_catalog
from .embeddings import SentenceTransformerEmbedder
from .index import load_or_build, read_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rebuild", action="store_true", help="reconstruir aunque el índice esté al día")
    args = parser.parse_args()

    catalog = load_catalog()
    missing = [doc.file for doc in catalog if not doc.path.exists()]
    if missing:
        raise SystemExit(f"Faltan PDFs en data/docs: {', '.join(missing)}")

    started = time.perf_counter()
    kb = load_or_build(SentenceTransformerEmbedder(), catalog, INDEX_DIR, rebuild=args.rebuild)
    manifest = read_manifest(INDEX_DIR) or {}

    print(f"Índice listo en {INDEX_DIR} ({time.perf_counter() - started:.1f} s)")
    print(f"  modelo de embeddings: {manifest.get('fingerprint', {}).get('embedding_model')}")
    print(f"  fragmentos: {len(kb)}  ·  dimensiones: {kb.vectors.shape[1]}")
    for doc_title, count in Counter(chunk.doc_title for chunk in kb.chunks).items():
        print(f"  - {doc_title}: {count} fragmentos")


if __name__ == "__main__":
    main()
