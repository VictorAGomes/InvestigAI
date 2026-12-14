from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from .contracts import (
    ClaimVerificationAgent,
    ExtractionAgent,
    SourceResearchAgent,
    SourceResearchRequest,
    SourceResearchResult,
)
from .database import DEFAULT_DB, save_extraction, save_source_research, save_verification
from .extractor import extract
from .identity import attribution_id, source_id


def process_news(
    text: str,
    *,
    extraction_agent: ExtractionAgent | None = None,
    source_agent: SourceResearchAgent | None = None,
    verifier: ClaimVerificationAgent | None = None,
    db_path: str | Path = DEFAULT_DB,
    persist: bool = True,
) -> dict[str, Any]:
    """Extrai atribuições e, se disponíveis, consulta o agente de fontes e o verificador.

    Sem source_agent, a pesquisa fica PENDENTE. Sem verifier, não há veredito:
    referências candidatas não são checagem factual. O veredito pede revisão humana.
    """
    if verifier is not None and source_agent is None:
        raise ValueError("O verificador precisa do agente de fontes.")
    extraction = extract(text, agent=extraction_agent)
    document = extraction["documento_id"]
    if persist:
        save_extraction(text, extraction, db_path)

    sources: list[dict[str, Any]] = []
    for source in extraction["fontes"]:
        sid = source_id(document, source["nome"], source["tipo"], source["url_citada"])
        attributions: list[dict[str, Any]] = []
        for item in source["atribuicoes"]:
            aid = attribution_id(document, sid, item["afirmacao"], item["trecho"])
            request = SourceResearchRequest(
                document_id=document,
                attribution_id=aid,
                source_id=sid,
                source_name=source["nome"],
                source_type=source["tipo"],
                cited_url=source["url_citada"],
                claim=item["afirmacao"],
                quote=item["trecho"],
                article_text=text,
            )
            verification: dict[str, Any] | None = None
            research: dict[str, Any] = {
                "status": "PENDENTE",
                "referencias": [],
                "observacao": None,
            }
            if source_agent is not None:
                outcome = source_agent.research(request)
                if not isinstance(outcome, SourceResearchResult):
                    raise TypeError("O agente de fontes deve devolver SourceResearchResult.")
                if outcome.attribution_id != aid:
                    raise ValueError("O agente de fontes devolveu um ID de atribuição diferente.")
                research = {
                    "status": outcome.status,
                    "referencias": [asdict(candidate) for candidate in outcome.candidates],
                    "observacao": outcome.note,
                }
                if persist:
                    save_source_research(request, outcome, db_path)
                if verifier is not None:
                    checked = verifier.verify(request, outcome)
                    if checked.attribution_id != aid:
                        raise ValueError("O verificador devolveu um ID de atribuição diferente.")
                    verification = {
                        "veredito": checked.verdict,
                        "url": checked.evidence_url,
                        "trecho": checked.excerpt,
                        "diferencas": list(checked.differences),
                        "observacao": checked.note,
                        "revisao_humana_necessaria": True,
                    }
                    if persist:
                        save_verification(request, checked, db_path)
            attribution = {
                "id": aid,
                "afirmacao": item["afirmacao"],
                "trecho": item["trecho"],
                "pesquisa_fonte": research,
            }
            if verification is not None:
                attribution["verificacao"] = verification
            attributions.append(attribution)
        sources.append({
            "id": sid,
            "nome": source["nome"],
            "tipo": source["tipo"],
            "url_citada": source["url_citada"],
            "atribuicoes": attributions,
        })
    return {"documento_id": document, "fontes": sources}
