import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from investigai.__main__ import main
from investigai.extractor import extract
from tests.test_extractor import FakeAgent, record


class CliTests(unittest.TestCase):
    def test_default_command_prints_only_citations(self):
        text = "Segundo o IBGE, a população cresceu."
        extraction = extract(text, FakeAgent([
            record("IBGE", "instituicao", text, "A população cresceu.")
        ]))
        output = io.StringIO()
        with patch("investigai.__main__.extract", return_value=extraction), \
                patch("sys.stdin", io.StringIO(text)), redirect_stdout(output):
            code = main(["--no-save"])
        self.assertEqual(code, 0)
        result = json.loads(output.getvalue())
        self.assertEqual(result["afirmacoes"][0]["fonte"]["nome"], "IBGE")
        self.assertNotIn("pesquisa_fonte", result["afirmacoes"][0])


if __name__ == "__main__":
    unittest.main()
