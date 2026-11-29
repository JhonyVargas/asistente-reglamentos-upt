# 🎓 Asistente de Reglamentos UPT — una aplicación RAG

Chat que responde preguntas sobre la normativa académica de la Universidad Privada de Tacna
(matrícula, evaluación, admisión, derechos y deberes del estudiante) **citando el reglamento,
el artículo y la página exacta** en que se basa cada respuesta. Construido y desplegado
**100 % con servicios gratuitos**.

> Proyecto académico **no oficial** (Actividad Grupal 01 – Unidad 3: *Retrieval-Augmented Generation*).
> No reemplaza la información oficial de la UPT.

| | |
|---|---|
| 🚀 Demo | [asistente-reglamentos-upt.onrender.com](https://asistente-reglamentos-upt.onrender.com) _(si estuvo inactiva, la primera visita tarda ~1 minuto en despertar)_ |
| 📝 Artículos | [Construimos un asistente RAG para los reglamentos de nuestra universidad (Dev.to)](https://dev.to/jhonyvargas/construimos-un-asistente-rag-para-los-reglamentos-de-nuestra-universidad-y-lo-desplegamos-gratis-1cac) |
| 🎬 Video | [youtu.be/0GH_oslqiIU](https://youtu.be/0GH_oslqiIU) |

## ¿Qué es RAG y por qué aquí?

Un modelo de lenguaje no conoce los reglamentos de la UPT, y si le preguntas igual responde
con seguridad… e inventa. **RAG** (*Retrieval-Augmented Generation*) lo resuelve en dos pasos:

1. **Recuperar**: buscar en los reglamentos los artículos relevantes para la pregunta.
2. **Generar**: pasarle al modelo solo esos artículos y pedirle que responda con ellos, citándolos.

Así la respuesta es verificable: cada afirmación lleva su referencia `[1]`, `[2]`… al artículo original.

## Arquitectura

```mermaid
flowchart LR
    subgraph Ingesta["Ingesta (una vez, se versiona en index/)"]
        A[PDF de reglamentos] --> B[Extracción de texto<br/>pypdf]
        B --> C[Limpieza y<br/>fragmentación por artículo]
        C --> D[Embeddings<br/>gemini-embedding-001]
        D --> E[(Índice FAISS<br/>+ BM25)]
    end
    subgraph Consulta["Consulta (app web)"]
        Q[Pregunta] --> R[Búsqueda híbrida<br/>semántica + BM25 + RRF]
        E --> R
        R --> G[Gemini Flash-Lite<br/>responde citando]
        G --> S[Respuesta con fuentes]
    end
```

## Decisiones de diseño (lo que lo hace "intermedio")

| Técnica | Qué hace | Dónde |
|---|---|---|
| **Fragmentación por artículo** | Corta en cada "Artículo N" en lugar de cada N caracteres; guarda título, capítulo y páginas como metadatos. Los artículos largos se parten en ventanas con solapamiento. | [`rag/chunking.py`](rag/chunking.py) |
| **Limpieza de PDF** | Quita encabezados y pies repetidos, páginas de índice y números de página; une líneas y palabras cortadas; tolera errores de OCR ("A rt. 6", "Alt. 8"). | [`rag/chunking.py`](rag/chunking.py) |
| **Contexto en cada fragmento** | Se indexa `documento | sección | artículo` + texto, para que la búsqueda sepa de dónde viene cada fragmento. | [`rag/chunking.py`](rag/chunking.py) |
| **Búsqueda híbrida + RRF** | Combina búsqueda semántica (entiende "jalar un curso" ≈ "desaprobar una asignatura") con BM25 (acierta en términos exactos) usando *Reciprocal Rank Fusion*. | [`rag/retriever.py`](rag/retriever.py) |
| **Embeddings asimétricos** | Los fragmentos se indexan como `RETRIEVAL_DOCUMENT` y las preguntas como `RETRIEVAL_QUERY`. | [`rag/embeddings.py`](rag/embeddings.py) |
| **Citas verificables** | Los fragmentos se numeran en el prompt y el modelo cita `[n]` tras cada afirmación; la app lista solo los fragmentos citados, con enlace a la página del PDF. | [`rag/generator.py`](rag/generator.py) |
| **Preguntas de seguimiento** | En un "¿y si es la cuarta vez?" se busca también con la pregunta anterior. | [`rag/pipeline.py`](rag/pipeline.py) |
| **Degradación elegante** | Sin API key o si se agota el límite gratuito, la app sigue funcionando: busca con BM25 y muestra los artículos relevantes. | [`rag/pipeline.py`](rag/pipeline.py) |
| **Índice versionado** | El índice se guarda en el repo con un *manifest* (modelo de embeddings, hash de cada PDF y del código de fragmentación). Solo se recalcula si algo cambia, y una prueba de CI avisa si quedó desactualizado: así ningún despliegue gasta cuota de la API. | [`rag/index.py`](rag/index.py) |

## Todo gratis

| Pieza | Servicio | Plan gratuito |
|---|---|---|
| Código | GitHub | Repositorio público |
| CI/CD | GitHub Actions | Ilimitado en repositorios públicos |
| Hosting | Render | 512 MB de RAM; se duerme tras 15 min sin visitas y despierta en ~1 min |
| Embeddings y modelo de lenguaje | API de Gemini (Google AI Studio) | Sin tarjeta, con límites de uso por minuto y por día |

¿Por qué embeddings por API y no un modelo local? Un modelo de embeddings local necesita PyTorch y
más de 1 GB de RAM; con la API, la app completa usa unos **175 MB** y cabe en el plan gratuito de Render.

> En el plan gratuito de Gemini, Google puede usar el contenido enviado para mejorar sus productos.
> Aquí solo se envían reglamentos públicos y las preguntas de los usuarios.

## Stack

| Capa | Herramienta |
|---|---|
| Lenguaje | Python 3.11 |
| Extracción de PDF | `pypdf` |
| Embeddings | `gemini-embedding-001` (768 dimensiones) vía SDK `google-genai` |
| Índice vectorial | `faiss-cpu` (`IndexFlatIP`, similitud coseno) |
| Búsqueda léxica | `rank-bm25` |
| Modelo de lenguaje | `gemini-3.5-flash-lite` vía SDK `google-genai` |
| Interfaz | Gradio 6 con tema propio: barra lateral, sugerencias y panel de fragmentos recuperados |
| CI/CD | GitHub Actions |
| Hosting | Render (Blueprint en [`render.yaml`](render.yaml)) |

## Estructura

```
├── app.py                  # Interfaz Gradio (punto de entrada)
├── rag/
│   ├── config.py           # Configuración por variables de entorno
│   ├── chunking.py         # PDF → fragmentos por artículo
│   ├── text.py             # Tokenización en español para BM25
│   ├── embeddings.py       # Embeddings con la API de Gemini
│   ├── index.py            # Índice FAISS + BM25, guardado y carga
│   ├── retriever.py        # Búsqueda híbrida con RRF
│   ├── generator.py        # Respuesta con Gemini y citas
│   ├── pipeline.py         # Orquestación del flujo RAG
│   └── ingest.py           # CLI: python -m rag.ingest
├── data/
│   ├── catalog.json        # Metadatos y URL oficial de cada reglamento
│   └── docs/               # PDF de los reglamentos
├── index/                  # Índice construido (fragmentos, vectores y manifest)
├── tests/                  # Pruebas (pytest)
├── render.yaml             # Definición del servicio en Render
└── .github/workflows/ci-cd.yml
```

## Ejecutar en local

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt

$env:GEMINI_API_KEY = "tu-clave"   # gratis en https://aistudio.google.com/apikey (sin ella: modo búsqueda)
python app.py                       # usa el índice de index/ y abre http://127.0.0.1:7860
```

Variables opcionales: `GEMINI_MODEL` (por defecto `gemini-3.5-flash-lite`) y `RAG_TOP_K`
(fragmentos recuperados, por defecto 6).

### Usar la app desde código

La app expone un endpoint de API, `/preguntar`, que devuelve la respuesta en Markdown con sus fuentes:

```python
from gradio_client import Client

client = Client("https://asistente-reglamentos-upt.onrender.com/")
print(client.predict("¿Cuántos créditos puedo llevar como máximo?", "Todos los reglamentos", api_name="/preguntar"))
```

## Pruebas

```powershell
ruff check .
pytest -q
```

Las pruebas usan embeddings falsos y un cliente de Gemini simulado: corren en segundos, sin red y
sin gastar cuota de la API.

## Despliegue automático (CI/CD)

Cada `push` a `main` ejecuta [`.github/workflows/ci-cd.yml`](.github/workflows/ci-cd.yml):

1. **Lint y pruebas**: `ruff` + `pytest`. Si algo falla, no se despliega.
2. **Despliegue**: llama al *deploy hook* de Render, que instala dependencias, verifica el índice
   (`python -m rag.ingest`, que solo recalcula si algo cambió) y publica la nueva versión. Render no
   despliega por su cuenta (`autoDeployTrigger: "off"`): solo lo hace cuando GitHub Actions lo aprueba.
3. **Prueba de humo**: espera a que la app responda en su URL pública.

Configuración inicial (una sola vez):

1. **API key de Gemini**: créala gratis en [Google AI Studio](https://aistudio.google.com/apikey).
2. **Render**: entra con tu cuenta de GitHub en [render.com](https://render.com) → **New → Blueprint** →
   elige este repositorio → pega la `GEMINI_API_KEY` cuando la pida → **Apply**.
3. **Deploy hook**: en Render, abre el servicio → **Settings → Deploy Hook** → copia la URL y guárdala en GitHub:
   ```powershell
   gh secret set RENDER_DEPLOY_HOOK_URL
   gh variable set RENDER_APP_URL --body "https://asistente-reglamentos-upt.onrender.com"
   ```

Mientras falte el secret `RENDER_DEPLOY_HOOK_URL`, el workflow solo ejecuta las pruebas.

## Documentos indexados

| Reglamento | Año | Fragmentos |
|---|---|---|
| [Matrícula, Estudios y Evaluación](https://www.upt.edu.pe/upt/sgc/assets/ckeditor/kcfinder/upload/files/REGLAMENTO_DE_MATRICULA_ESTUDIOS_Y_EVALUACION_DE_LA_UPT.pdf) | 2024 | 82 |
| [Reglamento del Estudiante](https://www.upt.edu.pe/upt/sgc/assets/ckeditor/kcfinder/upload/files/REGLAMENTO%20ESTUDIANTE%20UPT.pdf) (Res. 235-2018-UPT-CU) | 2018 | 27 |
| [Proceso de Admisión al Pregrado](https://www.upt.edu.pe/upt/sgc/assets/ckeditor/kcfinder/upload/files/REGLAMENTO_PROCESO_DE_ADMISION_PREGRADO_RES.473_2023_UPT_CU.pdf) (Res. 473-2023-UPT-CU) | 2023 | 91 |
| [Reglamento General de la UPT](https://www.upt.edu.pe/upt/sgc/assets/ckeditor/kcfinder/upload/files/REGLAMENTO_GENERAL_UPT(3).pdf) (Res. 020-2015-UPT-CU) | 2015 | 259 |

Para agregar un reglamento: copia el PDF a `data/docs/`, añádelo a `data/catalog.json`, ejecuta
`python -m rag.ingest` con tu `GEMINI_API_KEY` y haz commit de los cambios (incluida la carpeta `index/`).
En el plan gratuito la reconstrucción tarda unos 5 minutos por el límite de solicitudes por minuto.

## Limitaciones conocidas

- El Reglamento del Estudiante 2018 es un escaneo con OCR: los artículos 12 y 13 quedaron ilegibles y
  su contenido aparece dentro del artículo 11.
- Se usan las versiones publicadas en el portal de la UPT; alguna puede haber sido actualizada después.
- El plan gratuito de Gemini limita las consultas por minuto y por día; al agotarse, la app responde en
  modo búsqueda hasta que se renueve la cuota.
- En el plan gratuito de Render la app se duerme tras 15 minutos sin visitas: la primera consulta
  después de eso tarda alrededor de un minuto.

## Equipo

| Integrante | Tema de su artículo |
|---|---|
| _Nombre 1_ | Qué es RAG y cómo preparar los documentos (extracción y fragmentación por artículo) |
| _Nombre 2_ | Embeddings, FAISS y búsqueda híbrida con BM25 + RRF |
| _Nombre 3_ | Generación con Gemini: prompt, citas verificables y modo degradado |
| _Nombre 4_ | CI/CD con GitHub Actions y despliegue gratuito en Render |

## Licencia

Código bajo licencia MIT. Los reglamentos son documentos públicos de la Universidad Privada de Tacna,
incluidos únicamente con fines educativos.
