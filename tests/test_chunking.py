from rag.chunking import ARTICLE_RE, chunk_pages, clean_pages, reflow, split_long_text


def test_article_header_variants():
    for line, number in [
        ("Artículo 12 El estudiante...", 12),
        ("ARTÍCULO 3°.- Objeto", 3),
        ("Articulo 7 La comisión", 7),
        ("Art. 5 Son derechos", 5),
        ("Art.9 Las sanciones", 9),
        ("A rt. 6 Son deberes", 6),  # ruido de OCR
        ("Alt. 8 Se consideran", 8),  # ruido de OCR
    ]:
        match = ARTICLE_RE.match(line)
        assert match and int(match.group(1)) == number, line


def test_article_header_rejects_references():
    assert not ARTICLE_RE.match("conforme al artículo 34 del Estatuto")  # minúscula: referencia en una frase
    assert not ARTICLE_RE.match("Arts. 39 y 40 de la Ley")


def test_splits_by_article_and_keeps_section(sample_doc):
    pages = [
        [
            "REGLAMENTO DE PRUEBA",
            "TÍTULO I",
            "DISPOSICIONES GENERALES",
            "Artículo 1 El objeto del reglamento",
            "es regular.",
        ],
        [
            "CAPÍTULO II",
            "DE LA MATRÍCULA",
            "Artículo 2 La matrícula es semestral y obligatoria.",
            "Artículo 3 Requisitos:",
            "a) DNI",
            "b) Pago",
        ],
        ["Art. 40 de la Ley no es un artículo nuevo.", "Artículo 4 Fin del reglamento con texto suficiente."],
    ]
    chunks = chunk_pages(sample_doc, pages)
    labels = [c.label for c in chunks]
    assert labels == ["Artículo 1", "Artículo 2", "Artículo 3", "Artículo 4"]
    by_label = {c.label: c for c in chunks}
    assert by_label["Artículo 1"].section == "Título I: Disposiciones Generales"
    assert by_label["Artículo 2"].section == "Título I: Disposiciones Generales › Capítulo II: De La Matrícula"
    assert "a) DNI\nb) Pago" in by_label["Artículo 3"].text
    # "Art. 40" está fuera de orden: se queda dentro del artículo 3 en vez de abrir uno nuevo.
    assert "Art. 40 de la Ley" in by_label["Artículo 3"].text
    assert (by_label["Artículo 3"].page_start, by_label["Artículo 3"].page_end) == (2, 3)


def test_recovers_article_when_ocr_lost_prefix(sample_doc):
    pages = [
        ["Art. 6 Son deberes de los estudiantes cumplir.", "7 Se consideran faltas leves las que incumplen deberes."]
    ]
    labels = [c.label for c in chunk_pages(sample_doc, pages)]
    assert labels == ["Artículo 6", "Artículo 7"]


def test_removes_repeated_headers_and_page_numbers():
    words = ["alfa", "beta", "gamma", "delta", "épsilon"]
    pages = [["VICERRECTORADO ACADÉMICO", f"Página: {i}", f"Contenido {w}", str(i)] for i, w in enumerate(words, 1)]
    assert clean_pages(pages) == [[f"Contenido {w}"] for w in words]


def test_skips_index_pages():
    pages = [["ÍNDICE", "CAPÍTULO I .......... 3", "CAPÍTULO II .......... 5"], ["Artículo 1 Texto real."]]
    assert clean_pages(pages)[0] == []


def test_reflow_joins_broken_lines_and_hyphens():
    assert reflow(["El estudiante podrá matricu-", "larse en asignaturas", "obligatorias."]) == (
        "El estudiante podrá matricularse en asignaturas obligatorias."
    )


def test_split_long_text_windows_with_overlap():
    sentences = [f"Oración número {i} con algo de texto para ocupar espacio." for i in range(80)]
    pieces = split_long_text(" ".join(sentences), max_chars=600, target=400, overlap=120)
    assert len(pieces) > 1
    assert all(len(p) <= 520 for p in pieces)
    first_tail = pieces[0].split(". ")[-1]
    assert first_tail.rstrip(".") in pieces[1]  # el final de una ventana se repite al inicio de la siguiente
