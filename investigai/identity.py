from __future__ import annotations

import hashlib
import json


def document_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def source_id(document: str, name: str, kind: str, cited_url: str | None) -> str:
    # Preserva a chave usada nas bases já criadas. Pessoas e fontes anônimas
    # são identificadas somente dentro da notícia até existir resolução de entidades.
    scope = document if kind in {"pessoa", "anonima"} else ""
    value = f"{name.casefold()}\0{kind}\0{cited_url or ''}\0{scope}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def attribution_id(document: str, source: str, claim: str, quote: str) -> str:
    value = json.dumps([document, source, claim, quote], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(value.encode("utf-8")).hexdigest()
