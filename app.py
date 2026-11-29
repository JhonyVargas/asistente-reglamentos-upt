"""Interfaz web (Gradio). Es el punto de entrada de la app (en Render: `python app.py`)."""

from __future__ import annotations

import logging
import os

import gradio as gr

from rag.pipeline import RAGPipeline, message_text, render_hits

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

pipeline = RAGPipeline.from_env()

ALL_DOCS = "Todos los reglamentos"
DOC_IDS_BY_NAME = {doc.short: doc.id for doc in pipeline.catalog}
NO_SEARCH_YET = "_Haz una pregunta para ver qué artículos encontró el buscador._"
THINKING = "_Buscando en los reglamentos…_"

EXAMPLES = [
    {"text": "¿Qué pasa si desapruebo un curso por cuarta vez?"},
    {"text": "¿Cuántos créditos puedo llevar como máximo en un semestre?"},
    {"text": "¿Qué faltas se consideran graves?"},
    {"text": "¿Qué modalidades de admisión existen para el pregrado?"},
]

THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.indigo,
    secondary_hue=gr.themes.colors.sky,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    radius_size=gr.themes.sizes.radius_lg,
)

CSS = """
#main-col { max-width: 1040px; margin: 0 auto; width: 100%; }
#hero { display: flex; align-items: center; gap: 18px; flex-wrap: wrap; padding: 22px 26px; border-radius: 18px;
        background: linear-gradient(135deg, var(--primary-600) 0%, var(--primary-800) 100%); color: #fff; }
#hero .hero-icon { width: 52px; height: 52px; border-radius: 14px; background: rgba(255,255,255,.14);
                   display: flex; align-items: center; justify-content: center; flex-shrink: 0; }
#hero .hero-text { flex: 1 1 380px; min-width: 0; }
#hero h1 { margin: 0; font-size: 1.55rem; font-weight: 700; color: #fff; letter-spacing: -0.01em; }
#hero p { margin: 4px 0 0; font-size: .95rem; color: rgba(255,255,255,.88); max-width: 600px; }
#hero .hero-meta { display: flex; flex-direction: column; align-items: flex-end; gap: 8px; }
#hero .pill { display: inline-flex; align-items: center; gap: 8px; padding: 6px 12px; border-radius: 999px;
              background: rgba(255,255,255,.14); font-size: .82rem; font-weight: 500; white-space: nowrap;
              color: #fff; }
#hero .dot { width: 8px; height: 8px; border-radius: 50%; background: #4ade80;
             box-shadow: 0 0 0 3px rgba(74,222,128,.3); }
#hero .dot.off { background: #fbbf24; box-shadow: 0 0 0 3px rgba(251,191,36,.3); }
#chat { border-radius: 16px !important; }
.welcome { text-align: center; padding: 8px 12px 0; }
.welcome h2 { margin: 0 0 6px; font-size: 1.35rem; font-weight: 650; }
.welcome p { margin: 0 auto; max-width: 520px; opacity: .75; font-size: .95rem; }
#composer { align-items: center; gap: 10px; }
#composer textarea { min-height: 46px !important; padding-top: 12px !important; }
#composer button { min-height: 46px; white-space: nowrap; }
.side-title { font-size: .72rem !important; font-weight: 700 !important; letter-spacing: .08em;
              text-transform: uppercase; opacity: .7; margin: 18px 0 6px !important; }
.side-brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 1.02rem;
              margin-bottom: 4px; }
.doc-list a, .steps a { text-decoration: none; }
#app-footer { text-align: center; font-size: .8rem; opacity: .65; padding: 14px 0 6px; }
#chat button.example { border: 1px solid var(--border-color-primary) !important; border-radius: 14px !important;
                       background: var(--background-fill-secondary) !important;
                       transition: border-color .15s ease, transform .15s ease; }
#chat button.example:hover { border-color: var(--primary-500) !important; transform: translateY(-1px); }
@media (max-width: 640px) {
  #hero { padding: 18px; gap: 12px; }
  #hero h1 { font-size: 1.25rem; }
  #hero .hero-meta { align-items: flex-start; flex-direction: row; flex-wrap: wrap; }
  #composer { flex-wrap: wrap; }
  #composer > *:first-child { flex: 1 1 100% !important; min-width: 100% !important; }
  #composer > button { flex: 1 1 0 !important; min-width: 0 !important; }
}
"""

# En pantallas angostas (celulares) la barra lateral empieza cerrada para no tapar el chat.
JS = """
() => {
  if (window.innerWidth < 900) {
    setTimeout(() => {
      const toggle = document.querySelector('button.toggle-button[aria-label="Toggle Sidebar"]');
      if (toggle) toggle.click();
    }, 400);
  }
}
"""

BOOK_ICON = (
    "<svg width='28' height='28' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='1.8' "
    "stroke-linecap='round' stroke-linejoin='round'><path d='M4 19.5V5a2 2 0 0 1 2-2h13v16H6.5A2.5 2.5 0 0 0 4 "
    "21.5'/><path d='M4 19.5A2.5 2.5 0 0 1 6.5 17H19'/><path d='M9 7h6M9 11h4'/></svg>"
)

HERO = f"""
<div id="hero">
  <div class="hero-icon">{BOOK_ICON}</div>
  <div class="hero-text">
    <h1>Asistente de Reglamentos UPT</h1>
    <p>Resuelve tus dudas sobre matrícula, evaluación, admisión, derechos y deberes del estudiante,
       con el artículo y la página exacta de cada reglamento.</p>
  </div>
  <div class="hero-meta">
    <span class="pill"><span class="dot{"" if pipeline.generator else " off"}"></span>{pipeline.status_label}</span>
    <span class="pill">Proyecto académico no oficial</span>
  </div>
</div>
"""

WELCOME = """
<div class="welcome">
  <h2>¿En qué te ayudo?</h2>
  <p>Escribe tu duda con tus propias palabras. Cada respuesta cita el reglamento, el artículo y la página
     de donde sale, con enlace al PDF oficial.</p>
</div>
"""

DOCS_MARKDOWN = "\n".join(f"- [{doc.title}]({doc.url}) · {doc.year}" for doc in pipeline.catalog)

STEPS_MARKDOWN = """
1. **Busca** los artículos relevantes por significado y por palabras clave.
2. **Redacta** la respuesta solo con esos artículos.
3. **Cita** cada afirmación con su fuente: [1], [2]…
"""

FOOTER = """
<div id="app-footer">
  Proyecto académico <b>no oficial</b> elaborado por estudiantes. No reemplaza la información oficial de la
  Universidad Privada de Tacna: verifica los trámites importantes con tu Facultad.
</div>
"""


def _normalize(history: list) -> list[dict]:
    """Deja el historial como mensajes {role, content} con texto plano."""
    messages = []
    for message in history or []:
        role = message.get("role") if isinstance(message, dict) else getattr(message, "role", None)
        content = message.get("content") if isinstance(message, dict) else getattr(message, "content", None)
        if role in ("user", "assistant"):
            messages.append({"role": role, "content": message_text(content)})
    return messages


def add_question(question: str, history: list):
    question = (question or "").strip()
    if not question:
        return gr.update(), history
    return "", [*_normalize(history), {"role": "user", "content": question}]


def add_example(history: list, evt: gr.SelectData):
    return [*_normalize(history), {"role": "user", "content": evt.value["text"]}]


def answer(history: list, doc_choice: str):
    history = _normalize(history)
    if not history or history[-1]["role"] != "user":
        yield history, gr.update()
        return
    question, previous = history[-1]["content"], history[:-1]
    doc_ids = None if doc_choice in (None, ALL_DOCS) else {DOC_IDS_BY_NAME[doc_choice]}

    history.append({"role": "assistant", "content": THINKING})
    yield history, gr.update()
    hits_markdown = None
    for answer_markdown, hits in pipeline.answer_stream(question, previous, doc_ids):
        hits_markdown = hits_markdown or render_hits(hits)  # los fragmentos no cambian durante el streaming
        history[-1] = {"role": "assistant", "content": answer_markdown}
        yield history, hits_markdown


def ask(question: str, reglamento: str = ALL_DOCS) -> str:
    """Responde una pregunta sobre los reglamentos de la UPT y devuelve la respuesta en Markdown con sus fuentes."""
    doc_ids = None if reglamento in (None, ALL_DOCS) else {DOC_IDS_BY_NAME[reglamento]}
    final = ""
    for markdown, _ in pipeline.answer_stream(question, (), doc_ids):
        final = markdown
    return final


with gr.Blocks(title="Asistente de Reglamentos UPT") as demo:
    with gr.Sidebar(open=True, width=310):
        gr.HTML(f"<div class='side-brand'>{BOOK_ICON.replace('white', 'currentColor')} Asistente UPT</div>")
        gr.Markdown("Consultar en", elem_classes="side-title")
        doc_filter = gr.Dropdown(
            [ALL_DOCS, *DOC_IDS_BY_NAME], value=ALL_DOCS, show_label=False, container=False, interactive=True
        )
        gr.Markdown("Documentos indexados", elem_classes="side-title")
        gr.Markdown(DOCS_MARKDOWN, elem_classes="doc-list")
        gr.Markdown("Cómo funciona", elem_classes="side-title")
        gr.Markdown(STEPS_MARKDOWN, elem_classes="steps")

    with gr.Column(elem_id="main-col"):
        gr.HTML(HERO, padding=False)

        chatbot = gr.Chatbot(
            elem_id="chat",
            height=540,
            show_label=False,
            placeholder=WELCOME,
            examples=EXAMPLES,
            buttons=["copy"],
        )
        with gr.Row(elem_id="composer"):
            question_box = gr.Textbox(
                placeholder="Escribe tu pregunta sobre los reglamentos…",
                show_label=False,
                container=False,
                lines=1,
                max_lines=4,
                scale=1,
            )
            send_button = gr.Button("Preguntar", variant="primary", scale=0, min_width=130)
            clear_button = gr.Button("Nueva conversación", variant="secondary", scale=0, min_width=200)

        with gr.Accordion("Cómo se encontró la respuesta", open=False):
            retrieved = gr.Markdown(NO_SEARCH_YET)

        gr.HTML(FOOTER, padding=False)

    respond = {
        "fn": answer,
        "inputs": [chatbot, doc_filter],
        "outputs": [chatbot, retrieved],
        "api_visibility": "private",
    }
    question_box.submit(
        add_question, [question_box, chatbot], [question_box, chatbot], queue=False, api_visibility="private"
    ).then(**respond)
    send_button.click(
        add_question, [question_box, chatbot], [question_box, chatbot], queue=False, api_visibility="private"
    ).then(**respond)
    chatbot.example_select(add_example, [chatbot], [chatbot], queue=False, api_visibility="private").then(**respond)
    clear_button.click(lambda: ([], NO_SEARCH_YET), None, [chatbot, retrieved], queue=False, api_visibility="private")

    gr.api(ask, api_name="preguntar")


if __name__ == "__main__":
    # Render indica el puerto en la variable PORT y exige escuchar en 0.0.0.0; en local, solo en esta máquina.
    port = os.getenv("PORT")
    demo.launch(
        server_name="0.0.0.0" if port else "127.0.0.1",
        server_port=int(port or 7860),
        theme=THEME,
        css=CSS,
        js=JS,
        footer_links=[],
    )
