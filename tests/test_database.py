import sqlite3
import tempfile
import unittest
from pathlib import Path

from investigai.database import list_sources, save_extraction
from investigai.extractor import extract
from tests.test_extractor import FakeAgent, record


class DatabaseTests(unittest.TestCase):
    def test_saves_once_and_preserves_literal_offsets(self):
        text = "Segundo o IBGE, a população cresceu."
        result = extract(text, FakeAgent([
            record("IBGE", "instituicao", text, "A população cresceu.")
        ]))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "news.sqlite3"
            save_extraction(text, result, path)
            save_extraction(text, result, path)
            sources = list_sources(path)
            self.assertEqual(len(sources), 1)
            self.assertEqual(sources[0]["total_atribuicoes"], 1)
            self.assertIsNone(sources[0]["url_verificada"])
            with sqlite3.connect(path) as connection:
                row = connection.execute("SELECT quote, start_offset, end_offset FROM attributions").fetchone()
                self.assertEqual(text[row[1]:row[2]], row[0])
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0], 1)

    def test_invalid_quote_rolls_back_entire_extraction(self):
        text = "Segundo o IBGE, a população cresceu."
        result = extract(text, FakeAgent([
            record("IBGE", "instituicao", text, "A população cresceu.")
        ]))
        result["fontes"][0]["atribuicoes"][0]["trecho"] = "trecho ausente"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "news.sqlite3"
            with self.assertRaises(ValueError):
                save_extraction(text, result, path)
            with sqlite3.connect(path) as connection:
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0], 0)
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM sources").fetchone()[0], 0)

    def test_paraphrased_claim_is_not_saved(self):
        text = "Segundo o IBGE, a população cresceu."
        result = extract(text, FakeAgent([
            record("IBGE", "instituicao", text, "a população cresceu.")
        ]))
        result["fontes"][0]["atribuicoes"][0]["afirmacao"] = "houve crescimento populacional"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "news.sqlite3"
            with self.assertRaises(ValueError):
                save_extraction(text, result, path)
            with sqlite3.connect(path) as connection:
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0], 0)

    def test_same_person_name_in_two_articles_stays_separate(self):
        texts = [
            "Ana Lima afirmou que a ponte foi interditada em maio.",
            "Ana Lima afirmou que a ponte foi reaberta em junho.",
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "news.sqlite3"
            for text in texts:
                result = extract(text, FakeAgent([
                    record("Ana Lima", "pessoa", text, text.split("que ", 1)[1].rstrip("."))
                ]))
                save_extraction(text, result, path)
            self.assertEqual(len(list_sources(path)), 2)


if __name__ == "__main__":
    unittest.main()
