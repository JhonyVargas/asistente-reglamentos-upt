---
title: Asistente de Reglamentos UPT
emoji: 🎓
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.32.0
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
short_description: RAG que responde dudas sobre los reglamentos de la UPT
---

# 🎓 Asistente de Reglamentos UPT — una aplicación RAG

Chat que responde preguntas sobre la normativa académica de la Universidad Privada de Tacna
(matrícula, evaluación, admisión, derechos y deberes del estudiante) **citando el reglamento,
el artículo y la página exacta** en que se basa cada respuesta.

> Proyecto académico **no oficial** (Actividad Grupal 01 – Unidad 3: *Retrieval-Augmented Generation*).
> No reemplaza la información oficial de la UPT.

| | |
|---|---|
| 🚀 Demo | `https://huggingface.co/spaces/<usuario>/<space>` |
| 📝 Artículos | _(enlaces de Medium / Dev.to / Hashnode de cada integrante)_ |
| 🎬 Video | _(enlace del video)_ |

## ¿Qué es RAG y por qué aquí?

Un modelo de lenguaje no conoce los reglamentos de la UPT, y si le preguntas igual responde
con seguridad… e inventa. **RAG** (*Retrieval-Augmented Generation*) lo resuelve en dos pasos:

1. **Recuperar**: buscar en los reglamentos los artículos relevantes para la pregunta.
2. **Generar**: pasarle al modelo solo esos artículos y pedirle que responda con ellos, citándolos.

Así la respuesta es verificable: cada afirmación lleva su referencia `[1]`, `[2]`… al artículo original.

## Arquitectura

```mermaid
flowchart LR
    subgraph Ingesta["Ingesta (GitHub Actions)"]
        A[PDF de reglamentos] --> B[Extracción de texto<br/>pypdf]
        B --> C[Limpieza y<br/>fragmentación por artículo]
        C --> D[Embeddings<br/>multilingual-e5-small]
        D --> E[(Índice FAISS<br/>+ BM25)]
    end
    subgraph Consulta["Consulta (Hugging Face Space)"]
        Q[Pregunta] --> R[Búsqueda híbrida<br/>semántica + BM25 + RRF]
        E --> R
        R --> G[Claude con citas]
        G --> S[Respuesta con fuentes]
    end
```

## Decisiones de diseño (lo que lo hace "intermedio")

| Técnica | Qué hace | Dónde |
|---|---|---|
| **Fragmentación por artículo** | Corta en cada "Artículo N" en lugar de cada N caracteres; guarda título, capítulo y páginas como metadatos. Los artículos largos se parten en ventanas con solapamiento. | [`rag/chunking.py`](rag/chunking.py) |
| **Limpieza de PDF** | Quita encabezados y pies repetidos, páginas de índice y números de página; une líneas y palabras cortadas; tolera errores de OCR ("A rt. 6", "Alt. 8"). | [`rag/chunking.py`](rag/chunking.py) |
| **Contexto en cada fragmento** | Se indexa `documento | sección | artículo` + texto, para que la búsqueda entienda de dónde viene cada fragmento. | [`rag/chunking.py`](rag/chunking.py) |
| **Búsqueda híbrida + RRF** | Combina búsqueda semántica (entiende "jalar un curso" ≈ "desaprobar una asignatura") con BM25 (acierta en términos exactos) usando *Reciprocal Rank Fusion*. | [`rag/retriever.py`](rag/retriever.py) |
| **Citas verificables** | Cada fragmento se envía a Claude como documento con citas activadas; la respuesta indica la frase exacta del reglamento que respalda cada afirmación. | [`rag/generator.py`](rag/generator.py) |
| **Preguntas de seguimiento** | En un "¿y si es la cuarta vez?" se busca también con la pregunta anterior. | [`rag/pipeline.py`](rag/pipeline.py) |
| **Degradación elegante** | Sin API key, o si la API falla, la app sigue funcionando en *modo búsqueda* y muestra los artículos relevantes. | [`rag/pipeline.py`](rag/pipeline.py) |
| **Índice reproducible** | Un *manifest* guarda el modelo de embeddings y el hash de cada PDF; si algo cambia, el índice se reconstruye solo. | [`rag/index.py`](rag/index.py) |

## Stack

| Capa | Herramienta |
|---|---|
| Lenguaje | Python 3.11 |
| Extracción de PDF | `pypdf` |
| Embeddings | `sentence-transformers` + `intfloat/multilingual-e5-small` (384 dimensiones, corre en CPU) |
| Índice vectorial | `faiss-cpu` (`IndexFlatIP`, similitud coseno) |
| Búsqueda léxica | `rank-bm25` |
| Modelo de lenguaje | Claude (`claude-opus-5-5`) vía SDK oficial `anthropic` |
| Interfaz | Gradio 6 |
| CI/CD | GitHub Actions |
| Hosting | Hugging Face Spaces |

## Estructura

```
├── app.py                  # Interfaz Gradio (punto de entrada del Space)
├── rag/
│   ├── config.py           # Configuración por variables de entorno
│   ├── chunking.py         # PDF → fragmentos por artículo
│   ├── text.py             # Tokenización en español para BM25
│   ├── embeddings.py       # Modelo de embeddings
│   ├── index.py            # Índice FAISS + BM25, guardado y carga
│   ├── retriever.py        # Búsqueda híbrida con RRF
│   ├── generator.py        # Respuesta con Claude y citas
│   ├── pipeline.py         # Orquestación del flujo RAG
│   └── ingest.py           # CLI: python -m rag.ingest
├── data/
│   ├── catalog.json        # Metadatos y URL oficial de cada reglamento
│   └── docs/               # PDF de los reglamentos
├── scripts/deploy_hf.py    # Publica la app en Hugging Face
├── tests/                  # Pruebas (pytest)
└── .github/workflows/ci-cd.yml
```

## Ejecutar en local

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt

python -m rag.ingest                  # construye el índice (la primera vez descarga el modelo, ~470 MB)
$env:ANTHROPIC_API_KEY = "sk-ant-..." # opcional: sin clave funciona en modo búsqueda
python app.py                         # abre http://127.0.0.1:7860
```

Variables opcionales: `CLAUDE_MODEL` (por defecto `claude-opus-5-5`), `CLAUDE_EFFORT`
(`low` | `medium` | `high`; por defecto `medium`), `RAG_TOP_K` (fragmentos recuperados, por defecto 6).

## Pruebas

```powershell
ruff check .
pytest -q
```

Las pruebas usan un modelo de embeddings falso y un cliente de Claude simulado: corren en segundos,
sin descargar modelos ni gastar llamadas a la API.

## Despliegue automático (CI/CD)

Cada `push` a `main` ejecuta [`.github/workflows/ci-cd.yml`](.github/workflows/ci-cd.yml):

1. **Lint y pruebas**: `ruff` + `pytest`. Si algo falla, no se despliega.
2. **Construir el índice**: `python -m rag.ingest --rebuild` (con caché del modelo de embeddings).
3. **Publicar**: [`scripts/deploy_hf.py`](scripts/deploy_hf.py) crea el Space si no existe, guarda la API key
   como *secret* y sube el código, los PDF y el índice.

Configuración única en GitHub (**Settings → Secrets and variables → Actions**):

| Tipo | Nombre | Valor |
|---|---|---|
| Secret | `HF_TOKEN` | Token de Hugging Face con permiso **Write** ([crear aquí](https://huggingface.co/settings/tokens)) |
| Secret | `ANTHROPIC_API_KEY` | API key de Claude (opcional; sin ella el Space funciona en modo búsqueda) |
| Variable | `HF_SPACE_ID` | `tu-usuario-hf/asistente-reglamentos-upt` |

Mientras `HF_SPACE_ID` no exista, el workflow solo ejecuta las pruebas.

## Documentos indexados

| Reglamento | Año | Fragmentos |
|---|---|---|
| [Matrícula, Estudios y Evaluación](https://www.upt.edu.pe/upt/sgc/assets/ckeditor/kcfinder/upload/files/REGLAMENTO_DE_MATRICULA_ESTUDIOS_Y_EVALUACION_DE_LA_UPT.pdf) | 2024 | 82 |
| [Reglamento del Estudiante](https://www.upt.edu.pe/upt/sgc/assets/ckeditor/kcfinder/upload/files/REGLAMENTO%20ESTUDIANTE%20UPT.pdf) (Res. 235-2018-UPT-CU) | 2018 | 27 |
| [Proceso de Admisión al Pregrado](https://www.upt.edu.pe/upt/sgc/assets/ckeditor/kcfinder/upload/files/REGLAMENTO_PROCESO_DE_ADMISION_PREGRADO_RES.473_2023_UPT_CU.pdf) (Res. 473-2023-UPT-CU) | 2023 | 91 |
| [Reglamento General de la UPT](https://www.upt.edu.pe/upt/sgc/assets/ckeditor/kcfinder/upload/files/REGLAMENTO_GENERAL_UPT(3).pdf) (Res. 020-2015-UPT-CU) | 2015 | 259 |

Para agregar un reglamento: copia el PDF a `data/docs/`, añádelo a `data/catalog.json` y haz push.

## Limitaciones conocidas

- El Reglamento del Estudiante 2018 es un escaneo con OCR: los artículos 12 y 13 quedaron ilegibles y
  su contenido aparece dentro del artículo 11.
- Se usan las versiones publicadas en el portal de la UPT; alguna puede haber sido actualizada después.
- Si dos reglamentos se contradicen, el asistente lo indica y prioriza el más reciente.

## Equipo

| Integrante | Tema de su artículo |
|---|---|
| _Nombre 1_ | Qué es RAG y cómo preparar los documentos (extracción y fragmentación por artículo) |
| _Nombre 2_ | Embeddings, FAISS y búsqueda híbrida con BM25 + RRF |
| _Nombre 3_ | Generación con Claude: prompt, citas verificables y modo degradado |
| _Nombre 4_ | CI/CD con GitHub Actions y despliegue en Hugging Face Spaces |

## Licencia

Código bajo licencia MIT. Los reglamentos son documentos públicos de la Universidad Privada de Tacna,
incluidos únicamente con fines educativos.
