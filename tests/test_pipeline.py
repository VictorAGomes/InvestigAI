import sqlite3
import tempfile
import unittest
from pathlib import Path

from investigai.contracts import SourceCandidate, SourceResearchResult
from investigai.database import load_source_research
from investigai.pipeline import process_news
from tests.test_extractor import FakeAgent, record


class FakeSourceAgent:
    def __init__(self):
        self.requests = []

    def research(self, request):
        self.requests.append(request)
        return SourceResearchResult(
            attribution_id=request.attribution_id,
            status="ENCONTRADA",
            candidates=(SourceCandidate(
                url="https://example.org/relatorio",
                title="Relatório original",
                excerpt="A população cresceu.",
            ),),
            note="Referência candidata; conteúdo ainda não foi checado.",
        )


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.text = "Segundo o IBGE, a população cresceu."
        self.extraction_agent = FakeAgent([
            record("IBGE", "instituicao", self.text, "A população cresceu.")
        ])

    def test_without_source_agent_marks_research_pending(self):
        result = process_news(self.text, extraction_agent=self.extraction_agent, persist=False)
        source = result["fontes"][0]
        attribution = source["atribuicoes"][0]
        self.assertEqual(len(source["id"]), 64)
        self.assertEqual(len(attribution["id"]), 64)
        self.assertEqual(attribution["pesquisa_fonte"]["status"], "PENDENTE")

    def test_source_agent_receives_contract_and_research_is_persisted(self):
        source_agent = FakeSourceAgent()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "news.sqlite3"
            result = process_news(
                self.text,
                extraction_agent=self.extraction_agent,
                source_agent=source_agent,
                db_path=path,
            )
            request = source_agent.requests[0]
            attribution = result["fontes"][0]["atribuicoes"][0]
            self.assertEqual(request.article_text, self.text)
            self.assertEqual(request.source_name, "IBGE")
            self.assertEqual(request.attribution_id, attribution["id"])
            self.assertEqual(attribution["pesquisa_fonte"]["status"], "ENCONTRADA")
            self.assertEqual(attribution["pesquisa_fonte"]["referencias"][0]["url"], "https://example.org/relatorio")
            saved = load_source_research(attribution["id"], path)
            self.assertEqual(saved.status, "ENCONTRADA")
            self.assertEqual(saved.candidates[0].title, "Relatório original")

            process_news(
                self.text,
                extraction_agent=self.extraction_agent,
                source_agent=source_agent,
                db_path=path,
            )
            with sqlite3.connect(path) as connection:
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM attributions").fetchone()[0], 1)
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM source_research").fetchone()[0], 1)
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM source_candidates").fetchone()[0], 1)

    def test_rejects_result_for_another_attribution(self):
        class WrongAgent:
            def research(self, request):
                return SourceResearchResult(attribution_id="outro-id", status="NAO_ENCONTRADA")

        with self.assertRaisesRegex(ValueError, "ID de atribuição diferente"):
            process_news(
                self.text,
                extraction_agent=self.extraction_agent,
                source_agent=WrongAgent(),
                persist=False,
            )

    def test_candidate_url_must_be_http(self):
        with self.assertRaises(ValueError):
            SourceCandidate(url="file:///tmp/fonte", title="Arquivo local")


if __name__ == "__main__":
    unittest.main()
