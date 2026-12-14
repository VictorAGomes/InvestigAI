import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from investigai.__main__ import main
from investigai.agents.claim_verifier import ClaimVerifier, numbers, select_passages
from investigai.agents.openai_comparer import COMPARISON_SCHEMA, Comparison, OpenAIComparer
from investigai.agents.openai_judge import JudgeError
from investigai.contracts import SourceCandidate, SourceResearchResult, VerificationResult
from investigai.database import load_verification
from investigai.pipeline import process_news
from tests.test_extractor import FakeAgent, record
from tests.test_source_researcher import (BODY, CLAIM, OFFICIAL, SOURCE, FakeFetcher, FakeJudge, FakeSearch,
                                          request)
from investigai.agents.source_researcher import SourceAgent

FOUND = SourceResearchResult("a1", "ENCONTRADA", (SourceCandidate(OFFICIAL, "Título"),))


class FakeComparer:
    def __init__(self, relation="sustenta", excerpt=CLAIM, differences=(), error=None):
        self.answer = Comparison(relation, excerpt, differences, "porque sim")
        self.error = error
        self.seen = []

    def compare(self, facts):
        self.seen.append(facts)
        if self.error:
            raise self.error
        return self.answer


def verify(comparer, claim=CLAIM, body=BODY, research=FOUND, pages=None):
    fetcher = FakeFetcher({OFFICIAL: body} if pages is None else pages)
    return ClaimVerifier(fetcher, comparer).verify(request(claim=claim), research)


class ClaimVerifierTests(unittest.TestCase):
    def test_supported_claim_carries_url_and_literal_excerpt(self):
        result = verify(FakeComparer())
        self.assertEqual((result.verdict, result.evidence_url), ("SUSTENTADA", OFFICIAL))
        self.assertIn(result.excerpt, BODY)

    def test_contradiction(self):
        self.assertEqual(verify(FakeComparer("contradiz"), claim="40% é pobre").verdict, "CONTRADITA")

    def test_half_truth_needs_a_named_difference(self):
        distorted = verify(FakeComparer("parcial", differences=("recorte",)))
        self.assertEqual((distorted.verdict, distorted.differences), ("DISTORCIDA", ("recorte",)))
        self.assertEqual(verify(FakeComparer("parcial")).verdict, "NAO_VERIFICAVEL")

    def test_a_number_missing_from_the_excerpt_blocks_supported(self):
        result = verify(FakeComparer(), claim="40% da população é pobre")
        self.assertEqual(result.verdict, "NAO_VERIFICAVEL")
        self.assertIn("40", result.note)

    def test_thousands_separator_does_not_count_as_a_different_number(self):
        self.assertEqual(numbers("203.080.756 pessoas, 12,5%"), {"203080756", "12,5"})

    def test_invented_excerpt_never_gives_a_verdict(self):
        result = verify(FakeComparer("contradiz", excerpt="90% da população é rica"))
        self.assertEqual(result.verdict, "NAO_VERIFICAVEL")

    def test_without_a_confirmed_source_the_model_is_not_called(self):
        comparer = FakeComparer()
        doubtful = SourceResearchResult("a1", "INCONCLUSIVA", (SourceCandidate(OFFICIAL, "Título"),))
        self.assertEqual(verify(comparer, research=doubtful).verdict, "NAO_VERIFICAVEL")
        self.assertEqual(comparer.seen, [])

    def test_unreadable_page_and_failures_are_not_verdicts(self):
        self.assertEqual(verify(FakeComparer(), pages={}).verdict, "NAO_VERIFICAVEL")
        broken = verify(FakeComparer(error=JudgeError("API OpenAI respondeu HTTP 500.")))
        self.assertEqual(broken.verdict, "NAO_VERIFICAVEL")

    def test_long_documents_send_the_part_about_the_claim(self):
        filler = "\n".join(f"Art. {n} A lei trata de pessoa e de outras coisas." for n in range(2000))
        text = filler + "\nArt. 3000 O salário mínimo é nacionalmente unificado.\n" + filler
        selected = select_passages(text, "a lei diz que o salário mínimo é nacionalmente unificado")
        self.assertIn("nacionalmente unificado", selected)
        self.assertLess(len(selected), 13000)

    def test_a_verdict_requires_evidence(self):
        with self.assertRaises(ValueError):
            VerificationResult("a1", "SUSTENTADA")

    def test_pipeline_adds_and_persists_the_verdict(self):
        text = f"Segundo o {SOURCE}, {CLAIM}."
        extractor = FakeAgent([record(SOURCE, "documento", text, CLAIM)])
        source_agent = SourceAgent(FakeSearch([OFFICIAL]), FakeFetcher({OFFICIAL: BODY}), FakeJudge())
        verifier = ClaimVerifier(FakeFetcher({OFFICIAL: BODY}), FakeComparer())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "news.sqlite3"
            result = process_news(text, extraction_agent=extractor, source_agent=source_agent,
                                  verifier=verifier, db_path=path)
            attribution = result["fontes"][0]["atribuicoes"][0]
            self.assertEqual(attribution["verificacao"]["veredito"], "SUSTENTADA")
            self.assertTrue(attribution["verificacao"]["revisao_humana_necessaria"])
            self.assertEqual(load_verification(attribution["id"], path).verdict, "SUSTENTADA")

    def test_a_new_search_discards_the_old_verdict(self):
        text = f"Segundo o {SOURCE}, {CLAIM}."
        source_agent = SourceAgent(FakeSearch([OFFICIAL]), FakeFetcher({OFFICIAL: BODY}), FakeJudge())
        verifier = ClaimVerifier(FakeFetcher({OFFICIAL: BODY}), FakeComparer())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "news.sqlite3"
            options = {"source_agent": source_agent, "db_path": path}
            first = process_news(text, extraction_agent=FakeAgent([record(SOURCE, "documento", text, CLAIM)]),
                                 verifier=verifier, **options)
            process_news(text, extraction_agent=FakeAgent([record(SOURCE, "documento", text, CLAIM)]), **options)
            self.assertIsNone(load_verification(first["fontes"][0]["atribuicoes"][0]["id"], path))

    def test_verifier_needs_the_source_agent(self):
        with self.assertRaises(ValueError):
            process_news("x", verifier=ClaimVerifier(FakeFetcher({}), FakeComparer()), persist=False)

    def test_cli_flag_verifies(self):
        text = f"Segundo o {SOURCE}, {CLAIM}."
        extractor = FakeAgent([record(SOURCE, "documento", text, CLAIM)])
        source_agent = SourceAgent(FakeSearch([OFFICIAL]), FakeFetcher({OFFICIAL: BODY}), FakeJudge())
        output = io.StringIO()
        with patch("investigai.pipeline.extract", wraps=lambda t, agent=None: __import__(
                "investigai.extractor", fromlist=["extract"]).extract(t, extractor)), \
                patch("investigai.__main__.SourceAgent", return_value=source_agent), \
                patch("investigai.__main__.ClaimVerifier",
                      return_value=ClaimVerifier(FakeFetcher({OFFICIAL: BODY}), FakeComparer())), \
                patch("sys.stdin", io.StringIO(text)), redirect_stdout(output):
            code = main(["--verificar", "--no-save"])
        self.assertEqual(code, 0)
        attribution = json.loads(output.getvalue())["fontes"][0]["atribuicoes"][0]
        self.assertEqual(attribution["verificacao"]["veredito"], "SUSTENTADA")


class ComparerApiTests(unittest.TestCase):
    def test_uses_strict_schema_and_does_not_store(self):
        answer = {"trecho": CLAIM, "diferencas": ["numero"], "justificativa": "j", "relacao": "parcial"}
        response = {"status": "completed", "usage": {"input_tokens": 3, "output_tokens": 1},
                    "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(answer)}]}]}

        def fake_urlopen(req, timeout):
            body = json.loads(req.data)
            self.assertFalse(body["store"])
            self.assertEqual(body["text"]["format"]["schema"], COMPARISON_SCHEMA)
            return io.BytesIO(json.dumps(response).encode())

        comparer = OpenAIComparer(api_key="test-key", model="gpt-4o-mini")
        with patch("investigai.agents.openai_judge.urlopen", side_effect=fake_urlopen):
            self.assertEqual(comparer.compare({"conteudo": BODY}).differences, ("numero",))


if __name__ == "__main__":
    unittest.main()
