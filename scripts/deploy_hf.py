"""Publica la app en un Space de Hugging Face. Lo ejecuta GitHub Actions en cada push a main.

Variables de entorno:
    HF_TOKEN           token de Hugging Face con permiso de escritura (obligatorio)
    HF_SPACE_ID        "usuario/nombre-del-space" (obligatorio)
    ANTHROPIC_API_KEY  opcional: se guarda como secret del Space (sin ella, la app usa el modo búsqueda)
    CLAUDE_MODEL, CLAUDE_EFFORT  opcionales: se guardan como variables del Space
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent

# Solo lo que la app necesita para correr: ni tests, ni workflows, ni el entorno virtual.
FILES_TO_UPLOAD = [
    "app.py",
    "requirements.txt",
    "README.md",
    "rag/*.py",
    "data/catalog.json",
    "data/docs/*.pdf",
    "index/*",
]
# Archivos remotos que se borran si ya no existen localmente (evita restos de versiones anteriores).
STALE_PATTERNS = ["*.py", "rag/*", "data/**", "index/*"]


def main() -> None:
    token = os.environ.get("HF_TOKEN")
    space_id = os.environ.get("HF_SPACE_ID")
    if not token or not space_id:
        sys.exit("Faltan las variables HF_TOKEN y/o HF_SPACE_ID.")
    if not (ROOT / "index" / "manifest.json").exists():
        sys.exit("No hay índice construido. Ejecuta primero: python -m rag.ingest")

    api = HfApi(token=token)
    api.create_repo(space_id, repo_type="space", space_sdk="gradio", exist_ok=True)

    if api_key := os.environ.get("ANTHROPIC_API_KEY"):
        api.add_space_secret(space_id, "ANTHROPIC_API_KEY", api_key)
        print("Secret ANTHROPIC_API_KEY actualizado en el Space.")
    else:
        print("Sin ANTHROPIC_API_KEY: el Space funcionará en modo búsqueda.")
    for name in ("CLAUDE_MODEL", "CLAUDE_EFFORT"):
        if value := os.environ.get(name):
            api.add_space_variable(space_id, name, value)

    sha = os.environ.get("GITHUB_SHA", "local")[:7]
    api.upload_folder(
        repo_id=space_id,
        repo_type="space",
        folder_path=ROOT,
        allow_patterns=FILES_TO_UPLOAD,
        delete_patterns=STALE_PATTERNS,
        commit_message=f"Despliegue automático ({sha})",
    )
    print(f"Publicado en https://huggingface.co/spaces/{space_id}")


if __name__ == "__main__":
    main()
