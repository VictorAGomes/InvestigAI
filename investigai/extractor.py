from __future__ import annotations

import re
from typing import Any

from .agents.openai_extractor import OpenAIAgent
from .contracts import ExtractionAgent, ExtractionBatch, ExtractionError
from .identity import attribution_id, document_id, source_id

MAX_TEXT_LENGTH = 20_000
MAX_ATTRIBUTIONS = 60

# Alias mantido para quem já importava Agent deste módulo.
Agent = ExtractionAgent


def extract(text: str, agent: ExtractionAgent | None = None) -> dict[str, Any]:
    """Valida e agrupa as atribuições devolvidas pelo agente."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("A notícia precisa conter texto.")
    if len(text) > MAX_TEXT_LENGTH:
        raise ValueError(f"A notícia excede {MAX_TEXT_LENGTH} caracteres.")

    batch = (agent or OpenAIAgent()).extract(text)
    if not isinstance(batch, ExtractionBatch):
        raise ExtractionError("O agente extrator deve devolver ExtractionBatch.")
    if len(batch.attributions) > MAX_ATTRIBUTIONS:
        raise ExtractionError("A notícia excede o limite de atribuições.")

    grouped: dict[tuple[str, str, str | None], dict[str, Any]] = {}
    seen: set[tuple[str, str, str | None, str, str]] = set()
    for index, record in enumerate(batch.attributions, start=1):
        name = record.source_name
        kind = record.source_type
        url = record.cited_url
        claim = record.claim
        quote = record.quote
        if quote not in text or (url is not None and url not in text):
            raise ExtractionError(f"Atribuição {index}: fonte, trecho ou URL ausente da notícia.")
        if name not in quote:
            # O modelo às vezes muda apenas a capitalização da fonte. Usamos
            # a grafia literal presente no trecho, sem criar texto novo.
            match = re.search(re.escape(name), quote, flags=re.IGNORECASE)
            if match is None:
                raise ExtractionError(f"Atribuição {index}: fonte ausente do trecho.")
            name = match.group(0)
        if claim not in quote:
            # Corrige somente capitalização; a afirmação final continua literal.
            match = re.search(re.escape(claim), quote, flags=re.IGNORECASE)
            if match is None:
                raise ExtractionError(f"Atribuição {index}: afirmação não aparece literalmente no trecho.")
            claim = match.group(0)

        key = (name, kind, url)
        record_key = (name, kind, url, claim, quote)
        if record_key in seen:
            continue
        seen.add(record_key)
        source = grouped.setdefault(key, {
            "nome": name,
            "tipo": kind,
            "url_citada": url,
            "atribuicoes": [],
        })
        source["atribuicoes"].append({"afirmacao": claim, "trecho": quote})

    return {
        "documento_id": document_id(text),
        "fontes": list(grouped.values()),
    }


def claims_json(text: str, extraction: dict[str, Any]) -> dict[str, Any]:
    """Transforma a extração validada numa lista de afirmações para checagem."""
    document = document_id(text)
    if extraction.get("documento_id") != document:
        raise ValueError("A extração não corresponde ao texto recebido.")
    claims: list[dict[str, Any]] = []
    for source in extraction["fontes"]:
        sid = source_id(document, source["nome"], source["tipo"], source["url_citada"])
        for attribution in source["atribuicoes"]:
            claims.append({
                "id": attribution_id(document, sid, attribution["afirmacao"], attribution["trecho"]),
                "fonte": {
                    "id": sid,
                    "nome": source["nome"],
                    "tipo": source["tipo"],
                    "url_citada": source["url_citada"],
                },
                "afirmacao": attribution["afirmacao"],
                "trecho": attribution["trecho"],
            })
    return {"documento_id": document, "afirmacoes": claims}


def extract_claims(text: str, agent: ExtractionAgent | None = None) -> dict[str, Any]:
    """Recebe a notícia completa e devolve afirmações atribuídas para checagem."""
    return claims_json(text, extract(text, agent=agent))


# Aliases dos nomes anteriores, mantidos para não quebrar integrações iniciais.
citations_json = claims_json
extract_citations = extract_claims
