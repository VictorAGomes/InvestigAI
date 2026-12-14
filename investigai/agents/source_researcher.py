"""Agente de fontes: procura o documento ou a página original de cada fonte citada.

Implementa `SourceResearchAgent`. O fluxo é: URL citada -> busca -> leitura segura -> julgamento pelo
modelo -> (uma reescrita de consulta, se nada servir) -> status decidido em código.

  ENCONTRADA      página oficial que é o documento ou publicação da própria fonte e trata do assunto,
                  com trecho conferido literalmente no texto da página;
  INCONCLUSIVA    há dúvida (só páginas não oficiais, página oficial ilegível, falha, fonte vaga);
  NAO_ENCONTRADA  a busca funcionou e nenhuma página se identificou como sendo da fonte.

Nada disto é veredito sobre a afirmação.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from time import perf_counter
from urllib.parse import urlsplit

from ..contracts import SourceCandidate, SourceResearchRequest, SourceResearchResult
from ..search import SearchError, TavilySearch
from ..web import Page, WebFetcher
from .openai_judge import OpenAIJudge

# TODO: Confirmar os sufixos aceitos
OFFICIAL_SUFFIXES = ("gov.br", "leg.br", "jus.br", "mp.br", "def.br", "edu.br",
                     "un.org", "unicef.org", "who.int")  # ONU, UNICEF e OMS
MAX_PAGES = 5  # páginas lidas (cada uma é uma chamada ao modelo)
MAX_ATTEMPTS = 12  # inclui as que não abrem
# quem publica o texto das normas; a busca por uma lei começa por eles
LAW_DOMAINS = ("planalto.gov.br", "camara.leg.br", "senado.leg.br", "normas.leg.br", "in.gov.br")
_LEGAL_FIRST_WORDS = {"lei", "constituicao", "estatuto", "codigo", "decreto", "resolucao", "portaria",
                      "emenda", "consolidacao", "clt"}
_LEGAL_PHRASES = ("carta magna", "declaracao universal", "medida provisoria")
_ARTICLE = re.compile(r"^\s*art(?:\.|igo)?\s*\d", re.M | re.I)
MIN_ARTICLES = 5
MAX_CANDIDATES = 3
CONTENT_CHARS = 6000
_STOP = set("a o as os um uma de da do das dos em no na nos nas por para com que e ou ao se foi são sao".split())

# palavras que, sozinhas, não identificam documento nem instituição ("um estudo", "o relatório")
_VAGUE = set("um uma o a os as de da do estudo estudos relatorio relatorios pesquisa pesquisas levantamento "
             "boletim dados documento nota informe analise especialista especialistas pesquisadores cientistas "
             "fontes recente novo nova".split())


def is_vague(source_name: str) -> bool:
    return all(token in _VAGUE or token.isdigit() for token, _, _ in _tokens(source_name))


def is_legal(source_name: str) -> bool:
    words = [t for t, _, _ in _tokens(source_name)]
    return bool(words) and (words[0] in _LEGAL_FIRST_WORDS or " ".join(words).startswith(_LEGAL_PHRASES))


def has_legal_text(text: str) -> bool:
    """O texto de uma norma tem vários artigos no início de linha; um comentário sobre ela, não."""
    return len(_ARTICLE.findall(text)) >= MIN_ARTICLES


def names_source(source_name: str, url: str, page_text: str) -> bool:
    """Pelo menos metade dos termos próprios do nome aparece na página ou no domínio."""
    terms = {t for t, _, _ in _tokens(source_name)
             if len(t) > 2 and not t.isdigit() and t not in _VAGUE and t not in _STOP}
    if not terms:
        return True
    words = {t for t, _, _ in _tokens(page_text)}
    host = (urlsplit(url).hostname or "").replace("-", "")
    return 2 * sum(t in words or t in host for t in terms) >= len(terms)


def is_official(url: str) -> bool:
    """Casa só o domínio ou um subdomínio: `ibge.gov.br.exemplo.com` não passa."""
    host = (urlsplit(url).hostname or "").lower()
    return any(host == suffix or host.endswith("." + suffix) for suffix in OFFICIAL_SUFFIXES)


def _fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    return "".join(c for c in text if not unicodedata.combining(c)).casefold()


def _tokens(text: str) -> list[tuple[str, int, int]]:
    return [(_fold(m.group()), m.start(), m.end()) for m in re.finditer(r"\w+", text)]


def literal_excerpt(excerpt: str, text: str) -> str | None:
    """Devolve o trecho como está na página, ou None se o modelo o inventou ou alterou."""
    wanted = [t for t, _, _ in _tokens(excerpt)]
    if len(wanted) < 3:
        return None
    found = _tokens(text)
    words = [t for t, _, _ in found]
    for index in range(len(words) - len(wanted) + 1):
        if words[index:index + len(wanted)] == wanted:
            return text[found[index][1]:found[index + len(wanted) - 1][2]]
    return None


def relevant_content(text: str, terms: str, limit: int = CONTENT_CHARS) -> str:
    """Começo da página e os parágrafos mais parecidos com a afirmação, dentro do limite."""
    if len(text) <= limit:
        return text
    wanted = {t[:5] for t, _, _ in _tokens(terms) if t not in _STOP}
    head, rest = text[:1500], text[1500:]
    blocks = [rest[i:i + 500] for i in range(0, len(rest), 500)]
    ranked = sorted(range(len(blocks)), key=lambda i: -len(wanted & {t[:5] for t, _, _ in _tokens(blocks[i])}))
    chosen = sorted(ranked[:(limit - len(head)) // 500])
    return head + "\n[...]\n" + "\n[...]\n".join(blocks[i] for i in chosen)


@dataclass(frozen=True, slots=True)
class Finding:
    url: str
    title: str
    official: bool
    read: bool
    from_source: bool = False
    on_topic: bool = False
    excerpt: str | None = None
    error: str | None = None
    original: bool = False  # é o documento citado, não só uma página sobre ele


@dataclass
class ResearchTrace:
    """Observabilidade de uma pesquisa (não é persistida)."""

    attribution_id: str
    queries: list[str] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    agent_steps: list[dict[str, str | int]] = field(default_factory=list)
    llm_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    seconds: float = 0.0


class SourceAgent:
    def __init__(self, search=None, fetcher=None, judge=None, max_pages: int = MAX_PAGES):
        self.search = search or TavilySearch()
        self.fetcher = fetcher or WebFetcher()
        self.judge = judge or OpenAIJudge()
        self.max_pages = max_pages
        self.traces: list[ResearchTrace] = []
        self._pages: dict[str, Page] = {}  # memória: a mesma notícia repete fontes

    def research(self, request: SourceResearchRequest) -> SourceResearchResult:
        trace = ResearchTrace(request.attribution_id)
        self.traces.append(trace)
        start = perf_counter()
        before = [getattr(self.judge, name, 0) for name in ("calls", "tokens_in", "tokens_out")]
        try:
            return self._research(request, trace)
        except Exception as exc:  # o pipeline para se o agente levantar; a dúvida vira INCONCLUSIVA
            trace.failures.append(type(exc).__name__)
            return SourceResearchResult(request.attribution_id, "INCONCLUSIVA",
                                        note=f"A pesquisa falhou ({type(exc).__name__}).")
        finally:
            after = [getattr(self.judge, name, 0) for name in ("calls", "tokens_in", "tokens_out")]
            trace.llm_calls, trace.tokens_in, trace.tokens_out = (a - b for a, b in zip(after, before))
            trace.seconds = round(perf_counter() - start, 1)

    def _research(self, request: SourceResearchRequest, trace: ResearchTrace) -> SourceResearchResult:
        if request.source_type == "anonima":
            return SourceResearchResult(request.attribution_id, "INCONCLUSIVA",
                                        note="Fonte anônima: não há documento a procurar.")
        if is_vague(request.source_name):
            return SourceResearchResult(request.attribution_id, "INCONCLUSIVA",
                                        note="Referência vaga: não dá para saber qual documento procurar.")
        visited: set[str] = set()
        if request.cited_url:
            self._inspect(request, request.cited_url, "", trace, visited)

        claim_terms = " ".join(t for t, _, _ in _tokens(request.claim) if t not in _STOP)
        queries = [(f"{request.source_name} {claim_terms}", ()), (f"{request.source_name} site oficial", ())]
        if is_legal(request.source_name):
            queries.insert(0, (f"{request.source_name} texto integral publicação original", LAW_DOMAINS))
        for query, domains in queries:
            if self._solved(trace):
                break
            self._search(request, query, trace, visited, domains)
        if not self._solved(trace) and self._has_budget(trace):
            query = self.judge.rewrite_query({"fonte": request.source_name, "afirmacao": request.claim,
                                              "consultas_feitas": trace.queries})
            if query.strip() and query not in trace.queries:
                self._search(request, query, trace, visited)
        return self._conclude(request, trace)

    def _solved(self, trace: ResearchTrace) -> bool:
        return any(f.official and f.original and f.on_topic and f.excerpt for f in trace.findings)

    def _has_budget(self, trace: ResearchTrace) -> bool:
        return sum(f.read for f in trace.findings) < self.max_pages and len(trace.findings) < MAX_ATTEMPTS

    def _search(self, request, query: str, trace: ResearchTrace, visited: set[str],
                domains: tuple[str, ...] = ()) -> None:
        trace.queries.append(query)
        try:
            hits = self.search.search(query, domains=domains)
        except SearchError as exc:
            trace.failures.append(str(exc))
            return
        # oficiais primeiro, mantendo a ordem da busca entre iguais
        for hit in sorted(hits, key=lambda h: not is_official(h.url)):
            if self._solved(trace) or not self._has_budget(trace):
                return
            self._inspect(request, hit.url, hit.title, trace, visited)

    def _inspect(self, request, url: str, title: str, trace: ResearchTrace, visited: set[str]) -> None:
        if url in visited:
            return
        visited.add(url)
        page = self._pages.get(url)
        if page is None:
            page = self._pages[url] = self.fetcher.fetch(url)
        official = is_official(page.final_url if not page.error else url)
        title = page.title or title
        if page.error:
            trace.findings.append(Finding(url, title, official, read=False, error=page.error))
            return
        judgement = self.judge.judge({
            "fonte_citada": request.source_name, "tipo_da_fonte": request.source_type,
            "afirmacao": request.claim, "trecho_da_noticia": request.quote,
            "url": url, "titulo": title,
            "conteudo": relevant_content(page.text, f"{request.claim} {request.source_name}"),
        })
        content = f"{title} {page.text}"
        legal = is_legal(request.source_name)
        # uma lei pode ser citada por apelido; para as demais, o nome precisa aparecer
        from_source = (judgement.is_source_document and self._years_match(request.source_name, content)
                       and (legal or names_source(request.source_name, url, content)))
        trace.findings.append(Finding(
            url, title, official, read=True, from_source=from_source, on_topic=judgement.on_topic,
            excerpt=literal_excerpt(judgement.excerpt, page.text),
            original=from_source and (not legal or has_legal_text(page.text)),
        ))

    @staticmethod
    def _years_match(source_name: str, page_text: str) -> bool:
        return all(year in page_text for year in re.findall(r"\b(?:19|20)\d\d\b", source_name))

    def _conclude(self, request, trace: ResearchTrace) -> SourceResearchResult:
        found = [f for f in trace.findings if f.official and f.original and f.on_topic and f.excerpt]
        found.sort(key=lambda f: not any((urlsplit(f.url).hostname or "").endswith(d) for d in LAW_DOMAINS))
        doubtful = [f for f in trace.findings
                    if f not in found and ((f.read and f.from_source) or (not f.read and f.official))]
        doubtful.sort(key=lambda f: (not f.official, not f.from_source))
        failed = (f" A busca falhou em {len(trace.failures)} consulta(s) ({trace.failures[0]}) "
                  "Resultado incompleto.") if trace.failures else ""

        if found:
            status, chosen = "ENCONTRADA", found
            note = "Página oficial da fonte citada; a afirmação ainda não foi verificada."
        elif doubtful or trace.failures or not trace.queries:
            status, chosen = "INCONCLUSIVA", doubtful
            unread = sum(not f.read for f in doubtful)
            note = ("Há dúvida sobre a fonte: nenhuma página oficial foi confirmada como o documento citado."
                    + (f" {unread} página(s) oficial(is) não puderam ser lidas." if unread else ""))
        else:
            status, chosen = "NAO_ENCONTRADA", []
            note = f"Nenhuma página se identificou como sendo da fonte citada ({len(trace.findings)} consultadas)."

        candidates = tuple(
            SourceCandidate(url=f.url, title=(f.title.strip() or urlsplit(f.url).netloc)[:200],
                            excerpt=f.excerpt[:400] if f.excerpt else None)
            for f in chosen if urlsplit(f.url).scheme in {"http", "https"} and urlsplit(f.url).netloc
        )[:MAX_CANDIDATES]
        if status == "ENCONTRADA" and not candidates:
            status = "INCONCLUSIVA"
        return SourceResearchResult(request.attribution_id, status, candidates, note + failed)
