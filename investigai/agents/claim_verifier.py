"""Verificador: compara cada afirmação com o documento original achado pelo agente de fontes.

O modelo diz como o documento se relaciona com a afirmação; o veredito é decidido aqui:

  SUSTENTADA       o documento diz o mesmo, e todo número da afirmação está no trecho;
  DISTORCIDA       trata do mesmo fato, mas muda número, período, recorte, causa ou condição (meia verdade);
  CONTRADITA       o documento diz o contrário;
  NAO_VERIFICAVEL  sem documento original confirmado, sem trecho literal ou em caso de dúvida.

Todo resultado pede revisão humana.
"""

from __future__ import annotations

import math
import re

from ..contracts import SourceResearchRequest, SourceResearchResult, VerificationResult
from ..web import WebFetcher
from .openai_comparer import Comparison, OpenAIComparer
from .source_researcher import _STOP, _tokens, literal_excerpt

CONTENT_CHARS = 12000
BLOCK_CHARS = 800
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def numbers(text: str) -> set[str]:
    """Números do texto, sem o separador de milhar."""
    return {re.sub(r"\.(?=\d{3}\b)", "", n) for n in _NUMBER.findall(text)}


def select_passages(text: str, claim: str, limit: int = CONTENT_CHARS) -> str:
    """Começo do documento e os blocos com os termos mais raros da afirmação. Leis têm centenas de milhares
    de caracteres: termos comuns ("lei", "pessoa") não podem pesar tanto quanto os específicos."""
    if len(text) <= limit:
        return text
    blocks: list[str] = []
    current = ""
    for line in text.split("\n"):
        if current and len(current) + len(line) > BLOCK_CHARS:
            blocks.append(current)
            current = ""
        current += line[:2000] + "\n"
    blocks.append(current)
    wanted = {t[:6] for t, _, _ in _tokens(claim) if len(t) > 2 and t not in _STOP}
    present = [wanted & {t[:6] for t, _, _ in _tokens(block)} for block in blocks]
    weight = {term: math.log(1 + len(blocks) / (1 + sum(term in found for found in present))) for term in wanted}
    ranked = sorted(range(len(blocks)), key=lambda i: -sum(weight[t] for t in present[i]))
    chosen, size = {0}, len(blocks[0])
    for index in ranked:
        if size + len(blocks[index]) > limit:
            break
        if index not in chosen:
            chosen.add(index)
            size += len(blocks[index])
    return "[...]\n".join(blocks[i] for i in sorted(chosen))


def decide(claim: str, comparison: Comparison, excerpt: str) -> tuple[str, str]:
    """(veredito, observação) a partir da relação apontada pelo modelo e do trecho já conferido."""
    if comparison.relation == "contradiz":
        return "CONTRADITA", comparison.justification
    if comparison.relation in ("sustenta", "parcial") and comparison.differences:
        return "DISTORCIDA", comparison.justification
    if comparison.relation == "sustenta":
        missing = sorted(numbers(claim) - numbers(excerpt))
        if missing:
            return "NAO_VERIFICAVEL", f"O trecho não traz o(s) número(s) da afirmação: {', '.join(missing)}."
        return "SUSTENTADA", comparison.justification
    return "NAO_VERIFICAVEL", "Não foi possível dizer o que mudou em relação ao documento."


class ClaimVerifier:
    def __init__(self, fetcher=None, comparer=None):
        self.fetcher = fetcher or WebFetcher()
        self.comparer = comparer or OpenAIComparer()

    def verify(self, request: SourceResearchRequest, research: SourceResearchResult) -> VerificationResult:
        try:
            return self._verify(request, research)
        except Exception as exc:  # falha nunca vira veredito
            return VerificationResult(request.attribution_id, "NAO_VERIFICAVEL",
                                      note=f"A verificação falhou ({type(exc).__name__}).")

    def _verify(self, request, research) -> VerificationResult:
        if research.status != "ENCONTRADA":
            return VerificationResult(request.attribution_id, "NAO_VERIFICAVEL",
                                      note="O documento original não foi confirmado; não há com o que comparar.")
        read = 0
        for candidate in research.candidates:
            page = self.fetcher.fetch(candidate.url)
            if page.error:
                continue
            read += 1
            comparison = self.comparer.compare({
                "afirmacao": request.claim, "trecho_da_noticia": request.quote,
                "fonte_citada": request.source_name, "titulo": page.title or candidate.title,
                "conteudo": select_passages(page.text, request.claim),
            })
            excerpt = literal_excerpt(comparison.excerpt, page.text)
            if comparison.relation == "nao_trata" or excerpt is None:
                continue
            verdict, note = decide(request.claim, comparison, excerpt)
            return VerificationResult(request.attribution_id, verdict, candidate.url, excerpt[:400],
                                      comparison.differences if verdict == "DISTORCIDA" else (), note)
        return VerificationResult(request.attribution_id, "NAO_VERIFICAVEL",
                                  note="O documento encontrado não tem trecho que confirme ou negue a afirmação."
                                  if read else "Não foi possível reabrir o documento para comparar.")
