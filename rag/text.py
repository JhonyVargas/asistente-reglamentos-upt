"""Normalización y tokenización en español para la búsqueda léxica (BM25)."""

from __future__ import annotations

import re
import unicodedata

STOPWORDS = set(
    """
    a al algo algun alguna algunas alguno algunos ante antes aquel aquella aquellas aquellos aqui asi aun
    cada como con contra cual cuales cuando de del desde donde dos e el ella ellas ellos en entre era es esa
    esas ese eso esos esta estan estar estas este esto estos fue fueron ha han hasta hay la las le les lo los
    mas me mi mis muy ni no nos o otra otras otro otros para pero por porque puede pueden que quien se sea
    segun ser si sin sobre son su sus tal tambien te tiene tienen todo todos tu tus u un una uno unos y ya yo
    cual cuanto cuantos cuantas debo puedo hacer
    """.split()
)


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def light_stem(token: str) -> str:
    """Stemming mínimo: unifica singular y plural ("créditos" ~ "crédito", "sanciones" ~ "sanción")."""
    if len(token) > 5 and token.endswith("ones"):
        return token[:-2]
    if len(token) > 5 and token.endswith("es") and token[-3] in "rlnd":
        return token[:-2]
    if len(token) > 3 and token.endswith("s"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", strip_accents(text.lower()))
    return [light_stem(t) for t in tokens if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]
