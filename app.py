"""Interfaz web (Gradio). Es el punto de entrada de la app (en Render: `python app.py`)."""

from __future__ import annotations

import logging
import os

import gradio as gr

from rag.pipeline import RAGPipeline, render_hits

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

pipeline = RAGPipeline.from_env()

ALL_DOCS = "Todos los reglamentos"
DOC_IDS_BY_NAME = {doc.short: doc.id for doc in pipeline.catalog}
EXAMPLES = [
    "¿Qué pasa si desapruebo tres veces el mismo curso?",
    "¿Cuántos créditos puedo llevar como máximo en un semestre?",
    "¿Cuáles son los deberes de los estudiantes?",
    "¿Qué modalidades de admisión existen para el pregrado?",
    "¿Qué requisitos necesito para ser representante estudiantil?",
    "¿Qué faltas se consideran graves y qué sanciones tienen?",
]


def respond(message: str, history: list, doc_choice: str):
    doc_ids = None if doc_choice in (None, ALL_DOCS) else {DOC_IDS_BY_NAME[doc_choice]}
    hits_markdown = None
    for answer_markdown, hits in pipeline.answer_stream(message, history, doc_ids):
        hits_markdown = hits_markdown or render_hits(hits)  # los fragmentos no cambian durante el streaming
        yield answer_markdown, hits_markdown


DOCS_MARKDOWN = "\n".join(f"- **{doc.title}** ({doc.year}) · [PDF oficial]({doc.url})" for doc in pipeline.catalog)

with gr.Blocks(title="Asistente de Reglamentos UPT", fill_height=True) as demo:
    gr.Markdown(
        "# 🎓 Asistente de Reglamentos UPT\n"
        "Pregunta sobre matrícula, evaluación, admisión, derechos y deberes del estudiante. "
        "Cada respuesta cita el reglamento y el artículo exacto en que se basa.\n\n"
        f"{pipeline.mode_description}"
    )

    retrieved = gr.Markdown("_Todavía no hay búsquedas._", render=False)
    doc_filter = gr.Dropdown([ALL_DOCS, *DOC_IDS_BY_NAME], value=ALL_DOCS, label="Reglamento a consultar", render=False)

    gr.ChatInterface(
        fn=respond,
        chatbot=gr.Chatbot(
            height=460,
            placeholder="Escribe tu pregunta o elige un ejemplo de abajo.",
        ),
        textbox=gr.Textbox(placeholder="Ej.: ¿Cuántas veces puedo llevar un curso?", submit_btn="Preguntar"),
        additional_inputs=[doc_filter],
        additional_inputs_accordion="Filtrar por reglamento",
        additional_outputs=[retrieved],
        examples=[[question, ALL_DOCS] for question in EXAMPLES],
        cache_examples=False,
    )

    with gr.Accordion("🔎 Fragmentos recuperados (cómo se encontró la respuesta)", open=False):
        retrieved.render()

    with gr.Accordion("📚 Documentos indexados", open=False):
        gr.Markdown(DOCS_MARKDOWN)

    gr.Markdown(
        "<small>Proyecto académico **no oficial**, elaborado por estudiantes con fines educativos. "
        "No reemplaza la información oficial de la Universidad Privada de Tacna: verifica siempre "
        "los trámites importantes con tu Facultad.</small>"
    )


if __name__ == "__main__":
    # Render indica el puerto en la variable PORT y exige escuchar en 0.0.0.0; en local, solo en esta máquina.
    port = os.getenv("PORT")
    demo.launch(
        server_name="0.0.0.0" if port else "127.0.0.1",
        server_port=int(port or 7860),
        theme=gr.themes.Soft(),
    )
