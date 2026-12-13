import io
import json
import unittest
from unittest.mock import patch

from investigai.contracts import ExtractionBatch, MODEL_FIELDS
from investigai.extractor import ExtractionError, OpenAIAgent, extract, extract_claims
from investigai.agents.openai_extractor import EXTRACTION_SCHEMA


TEXT = (
    "Segundo o levantamento de 2024 do IBGE, 20% da população é pobre. "
    "De acordo com o relatório de 2023 da Defesa Civil, a ponte central foi interditada em maio."
)


class FakeAgent:
    def __init__(self, records):
        self.records = records

    def extract(self, text):
        return ExtractionBatch.from_model_output({"atribuicoes": self.records})


def record(name, kind, quote, claim, url=None):
    return {
        "nome_fonte": name,
        "tipo_fonte": kind,
        "url_citada": url,
        "afirmacao": claim,
        "trecho": quote,
    }


class ExtractorTests(unittest.TestCase):
    def test_groups_sources_and_deduplicates_repeated_attribution(self):
        first = record(
            "levantamento de 2024 do IBGE", "documento",
            "Segundo o levantamento de 2024 do IBGE, 20% da população é pobre.",
            "20% da população é pobre",
        )
        second = record(
            "relatório de 2023 da Defesa Civil", "documento",
            "De acordo com o relatório de 2023 da Defesa Civil, a ponte central foi interditada em maio.",
            "a ponte central foi interditada em maio",
        )
        result = extract(TEXT, FakeAgent([first, first, second]))
        self.assertEqual(
            [source["nome"] for source in result["fontes"]],
            ["levantamento de 2024 do IBGE", "relatório de 2023 da Defesa Civil"],
        )
        self.assertEqual(len(result["fontes"][0]["atribuicoes"]), 1)
        self.assertEqual(len(result["documento_id"]), 64)

    def test_empty_attributions_are_valid(self):
        result = extract("Choveu na cidade.", FakeAgent([]))
        self.assertEqual(result["fontes"], [])

    def test_public_extractor_returns_citations_without_research_fields(self):
        quote = "Segundo o levantamento de 2024 do IBGE, 20% da população é pobre."
        result = extract_claims(TEXT, FakeAgent([
            record("levantamento de 2024 do IBGE", "documento", quote, "20% da população é pobre")
        ]))
        citation = result["afirmacoes"][0]
        self.assertEqual(citation["fonte"]["nome"], "levantamento de 2024 do IBGE")
        self.assertEqual(citation["afirmacao"], "20% da população é pobre")
        self.assertEqual(citation["trecho"], quote)
        self.assertEqual(len(citation["id"]), 64)
        self.assertNotIn("pesquisa_fonte", citation)
        self.assertNotIn("fontes", result)

    def test_rejects_invented_source_or_quote(self):
        for bad in (
            record("Ministério", "instituicao", "Segundo o levantamento de 2024 do IBGE, 20% da população é pobre.", "20% da população é pobre"),
            record("IBGE", "instituicao", "O IBGE confirmou dados inexistentes.", "confirmou dados inexistentes"),
            record("IBGE", "instituicao", "Segundo o levantamento de 2024 do IBGE, 20% da população é pobre.", "20% da população é pobre", "https://inventado.test"),
        ):
            with self.subTest(bad=bad), self.assertRaises(ExtractionError):
                extract(TEXT, FakeAgent([bad]))

    def test_rejects_paraphrased_claim(self):
        quote = "Segundo o levantamento de 2024 do IBGE, 20% da população é pobre."
        with self.assertRaisesRegex(ExtractionError, "afirmação não aparece literalmente"):
            extract(TEXT, FakeAgent([
                record("levantamento de 2024 do IBGE", "documento", quote, "um quinto dos habitantes é pobre")
            ]))

    def test_uses_literal_case_for_source_name(self):
        text = "A Prefeitura afirmou que a ponte foi interditada em maio."
        result = extract_claims(text, FakeAgent([
            record("prefeitura", "instituicao", text, "a ponte foi interditada em maio")
        ]))
        self.assertEqual(result["afirmacoes"][0]["fonte"]["nome"], "Prefeitura")

    def test_rejects_empty_or_oversized_input_before_calling_agent(self):
        with self.assertRaises(ValueError):
            extract("  ", FakeAgent([]))
        with self.assertRaises(ValueError):
            extract("a" * 20_001, FakeAgent([]))

    def test_rest_request_and_structured_response(self):
        output = {"atribuicoes": [record(
            "levantamento de 2024 do IBGE", "documento",
            "Segundo o levantamento de 2024 do IBGE, 20% da população é pobre.",
            "20% da população é pobre",
        )]}
        response = {"status": "completed", "output": [{"type": "message", "content": [
            {"type": "output_text", "text": json.dumps(output)}
        ]}]}

        def fake_urlopen(request, timeout):
            body = json.loads(request.data)
            self.assertEqual(body["store"], False)
            self.assertEqual(body["text"]["format"]["type"], "json_schema")
            self.assertEqual(body["text"]["format"]["strict"], True)
            self.assertEqual(json.loads(body["input"])["noticia"], TEXT)
            self.assertEqual(timeout, 60)
            return io.BytesIO(json.dumps(response).encode())

        with patch("investigai.agents.openai_extractor.urlopen", side_effect=fake_urlopen):
            batch = OpenAIAgent(api_key="test-key", model="gpt-4o-mini").extract(TEXT)
        self.assertIsInstance(batch, ExtractionBatch)
        self.assertEqual(batch.attributions[0].source_name, "levantamento de 2024 do IBGE")

    def test_model_schema_matches_extraction_contract(self):
        item_schema = EXTRACTION_SCHEMA["properties"]["atribuicoes"]["items"]
        self.assertEqual(set(item_schema["properties"]), MODEL_FIELDS)
        self.assertEqual(set(item_schema["required"]), MODEL_FIELDS)

    def test_refusal_is_an_error(self):
        response = {"status": "completed", "output": [{"type": "message", "content": [
            {"type": "refusal", "refusal": "Não posso ajudar."}
        ]}]}
        with patch("investigai.agents.openai_extractor.urlopen", return_value=io.BytesIO(json.dumps(response).encode())):
            with self.assertRaisesRegex(ExtractionError, "recusou"):
                OpenAIAgent(api_key="test-key").extract(TEXT)


if __name__ == "__main__":
    unittest.main()
