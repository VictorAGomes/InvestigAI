import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from investigai.__main__ import main
from investigai.agents.multi_researcher import MultiSourceAgent, ScoutResult, SearchScout
from investigai.contracts import SourceResearchResult
from investigai.search import SearchError, SearchHit
from tests.test_extractor import FakeAgent, record
from tests.test_source_researcher import (
    BODY, CLAIM, OFFICIAL, PRESS, SOURCE, FakeFetcher, FakeJudge, FakeSearch, request,
)


class FakeScout:
    def __init__(self, role, query, urls=(), error=None):
        self.role, self.query, self.urls, self.error = role, query, urls, error
        self.calls = 0

    def research(self, request):
        self.calls += 1
        if self.error:
            raise SearchError(self.error)
        return ScoutResult(self.role, self.query,
                           tuple(SearchHit(url, f"{self.role}: {url}") for url in self.urls))


class FakePlanner:
    def __init__(self, query):
        self.query = query
        self.instructions = []

    def _ask(self, name, schema, instructions, facts):
        self.instructions.append(instructions)
        return {"consulta": self.query}


class MultiSourceAgentTests(unittest.TestCase):
    def test_two_scouts_search_independently_and_reviewer_deduplicates_pages(self):
        first = FakeScout("institucional", "busca instituição", (PRESS, OFFICIAL))
        second = FakeScout("documental", "busca documento", (OFFICIAL,))
        source = MultiSourceAgent(
            scouts=(first, second), search=FakeSearch(),
            fetcher=FakeFetcher({PRESS: BODY, OFFICIAL: BODY}), judge=FakeJudge(),
        )

        result = source.research(request())

        self.assertEqual(result.status, "ENCONTRADA")
        self.assertEqual(result.candidates[0].url, OFFICIAL)
        self.assertEqual((first.calls, second.calls), (1, 1))
        self.assertEqual(source.traces[-1].queries, ["busca instituição", "busca documento"])
        self.assertEqual(len(source.traces[-1].findings), 1)
        self.assertEqual([step["agente"] for step in source.traces[-1].agent_steps],
                         ["institucional", "documental", "revisor"])

    def test_one_scout_failure_does_not_stop_the_other(self):
        source = MultiSourceAgent(
            scouts=(FakeScout("institucional", "x", error="busca indisponível"),
                    FakeScout("documental", "documento", (OFFICIAL,))),
            search=FakeSearch(), fetcher=FakeFetcher({OFFICIAL: BODY}), judge=FakeJudge(),
        )
        result = source.research(request())
        self.assertEqual(result.status, "ENCONTRADA")
        self.assertIn("institucional", source.traces[-1].failures[0])

    def test_cited_original_is_checked_before_spending_search_calls(self):
        first = FakeScout("institucional", "x")
        second = FakeScout("documental", "y")
        source = MultiSourceAgent(
            scouts=(first, second), fetcher=FakeFetcher({OFFICIAL: BODY}), judge=FakeJudge(),
        )
        result = source.research(request(cited_url=OFFICIAL))
        self.assertEqual(result.status, "ENCONTRADA")
        self.assertEqual((first.calls, second.calls), (0, 0))

    def test_search_failure_without_evidence_is_inconclusive(self):
        source = MultiSourceAgent(
            scouts=(FakeScout("institucional", "x", error="falhou"),
                    FakeScout("documental", "y")),
            search=FakeSearch(), fetcher=FakeFetcher({}), judge=FakeJudge(),
        )
        self.assertEqual(source.research(request()).status, "INCONCLUSIVA")

    def test_unopened_official_result_cannot_be_called_not_found(self):
        urls = tuple(f"https://site{index}.gov.br/documento" for index in range(6))
        source = MultiSourceAgent(
            scouts=(FakeScout("institucional", "x", urls), FakeScout("documental", "y")),
            search=FakeSearch(), fetcher=FakeFetcher({url: "Texto alheio" for url in urls}),
            judge=FakeJudge(source=False, topic=False, excerpt=""), max_pages=1,
        )
        result = source.research(request())
        self.assertEqual(result.status, "INCONCLUSIVA")
        self.assertIn("não puderam ser examinadas", result.note)

    def test_document_scout_restricts_law_search(self):
        search = FakeSearch()
        scout = SearchScout("documental", search=search, planner=FakePlanner("Lei Geral texto integral"))
        result = scout.research(request(source_name="Lei Geral de Proteção de Dados"))
        self.assertEqual(result.query, "Lei Geral texto integral")
        self.assertIn("planalto.gov.br", search.domains[0])

    def test_cli_selects_multiagent_and_verifier(self):
        text = f"Segundo o {SOURCE}, {CLAIM}."
        extraction = FakeAgent([record(SOURCE, "documento", text, CLAIM)])
        output = io.StringIO()

        class FakeVerifier:
            def verify(self, source_request, research):
                from investigai.contracts import VerificationResult
                return VerificationResult(source_request.attribution_id, "NAO_VERIFICAVEL")

        with patch("investigai.pipeline.extract", wraps=lambda t, agent=None: __import__(
                "investigai.extractor", fromlist=["extract"]).extract(t, extraction)), \
                patch("investigai.__main__.MultiSourceAgent") as multi, \
                patch("investigai.__main__.ClaimVerifier", return_value=FakeVerifier()), \
                patch("sys.stdin", io.StringIO(text)), redirect_stdout(output):
            multi.return_value.research.side_effect = lambda req: SourceResearchResult(
                req.attribution_id, "NAO_ENCONTRADA")
            code = main(["--arquitetura", "multiagente", "--verificar", "--no-save"])

        self.assertEqual(code, 0)
        multi.assert_called_once()
        item = json.loads(output.getvalue())["fontes"][0]["atribuicoes"][0]
        self.assertEqual(item["pesquisa_fonte"]["status"], "NAO_ENCONTRADA")
        self.assertEqual(item["verificacao"]["veredito"], "NAO_VERIFICAVEL")


if __name__ == "__main__":
    unittest.main()
