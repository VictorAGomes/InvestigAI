from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol, Self
from urllib.parse import urlparse

ResearchStatus = Literal["ENCONTRADA", "NAO_ENCONTRADA", "INCONCLUSIVA"]
SOURCE_TYPES = {"pessoa", "instituicao", "documento", "site", "anonima", "outra"}
MODEL_FIELDS = {"nome_fonte", "tipo_fonte", "url_citada", "afirmacao", "trecho"}


class ExtractionError(ValueError):
    """Resposta da API ou extração inválida; nada deve ser salvo."""


@dataclass(frozen=True, slots=True)
class ExtractedAttribution:
    source_name: str
    source_type: str
    cited_url: str | None
    claim: str
    quote: str

    def __post_init__(self) -> None:
        if any(not isinstance(value, str) or not value.strip() for value in (
            self.source_name, self.source_type, self.claim, self.quote
        )):
            raise ExtractionError("A atribuição contém texto vazio ou inválido.")
        if self.source_type not in SOURCE_TYPES:
            raise ExtractionError("Tipo de fonte inválido.")
        if self.cited_url is not None and (
            not isinstance(self.cited_url, str) or not self.cited_url.strip()
        ):
            raise ExtractionError("URL citada inválida.")

    @classmethod
    def from_model_output(cls, value: Any) -> Self:
        if not isinstance(value, dict) or set(value) != MODEL_FIELDS:
            raise ExtractionError("Campos da atribuição inválidos.")
        return cls(
            source_name=value["nome_fonte"],
            source_type=value["tipo_fonte"],
            cited_url=value["url_citada"],
            claim=value["afirmacao"],
            quote=value["trecho"],
        )


@dataclass(frozen=True, slots=True)
class ExtractionBatch:
    attributions: tuple[ExtractedAttribution, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.attributions, tuple) or any(
            not isinstance(item, ExtractedAttribution) for item in self.attributions
        ):
            raise ExtractionError("A extração deve conter atribuições tipadas.")

    @classmethod
    def from_model_output(cls, value: Any) -> Self:
        if not isinstance(value, dict) or set(value) != {"atribuicoes"}:
            raise ExtractionError("Formato de extração inesperado.")
        if not isinstance(value["atribuicoes"], list):
            raise ExtractionError("A extração deve conter uma lista de atribuições.")
        return cls(tuple(ExtractedAttribution.from_model_output(item) for item in value["atribuicoes"]))


class ExtractionAgent(Protocol):
    """Devolve atribuições tipadas; extractor.extract valida sua literalidade."""

    def extract(self, text: str) -> ExtractionBatch: ...


@dataclass(frozen=True, slots=True)
class SourceResearchRequest:
    """Uma atribuição da notícia entregue ao agente de pesquisa de fontes."""

    document_id: str
    attribution_id: str
    source_id: str
    source_name: str
    source_type: str
    cited_url: str | None
    claim: str
    quote: str
    article_text: str


@dataclass(frozen=True, slots=True)
class SourceCandidate:
    """Documento encontrado. Candidato não é evidência de veracidade."""

    url: str
    title: str
    excerpt: str | None = None

    def __post_init__(self) -> None:
        parsed = urlparse(self.url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("A URL candidata deve usar HTTP ou HTTPS.")
        if not self.title.strip():
            raise ValueError("A referência candidata precisa de título.")
        if self.excerpt is not None and not self.excerpt.strip():
            raise ValueError("O excerto candidato não pode ser vazio.")


@dataclass(frozen=True, slots=True)
class SourceResearchResult:
    """Resultado da busca de fontes, sem veredito sobre a afirmação."""

    attribution_id: str
    status: ResearchStatus
    candidates: tuple[SourceCandidate, ...] = ()
    note: str | None = None

    def __post_init__(self) -> None:
        if self.status not in {"ENCONTRADA", "NAO_ENCONTRADA", "INCONCLUSIVA"}:
            raise ValueError("Estado de pesquisa de fontes inválido.")
        if not isinstance(self.candidates, tuple) or any(
            not isinstance(candidate, SourceCandidate) for candidate in self.candidates
        ):
            raise ValueError("As referências candidatas devem ser uma tupla de SourceCandidate.")
        if self.status == "ENCONTRADA" and not self.candidates:
            raise ValueError("ENCONTRADA exige ao menos uma referência candidata.")
        if self.status == "NAO_ENCONTRADA" and self.candidates:
            raise ValueError("NAO_ENCONTRADA não pode conter referências candidatas.")


class SourceResearchAgent(Protocol):
    """Implemente apenas este método para conectar o agente de fontes."""

    def research(self, request: SourceResearchRequest) -> SourceResearchResult: ...


Verdict = Literal["SUSTENTADA", "DISTORCIDA", "CONTRADITA", "NAO_VERIFICAVEL"]


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Comparação de uma afirmação com o documento original. Sempre passa por revisão humana."""

    attribution_id: str
    verdict: Verdict
    evidence_url: str | None = None
    excerpt: str | None = None
    differences: tuple[str, ...] = ()
    note: str | None = None

    def __post_init__(self) -> None:
        if self.verdict not in {"SUSTENTADA", "DISTORCIDA", "CONTRADITA", "NAO_VERIFICAVEL"}:
            raise ValueError("Veredito inválido.")
        if self.verdict != "NAO_VERIFICAVEL" and not (self.evidence_url and self.excerpt):
            raise ValueError("Um veredito exige a URL e o trecho do documento.")


class ClaimVerificationAgent(Protocol):
    def verify(self, request: SourceResearchRequest, research: SourceResearchResult) -> VerificationResult: ...
