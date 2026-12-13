import unittest
from collections import Counter

from evals.run import load_cases


class CorpusTests(unittest.TestCase):
    def test_corpus_has_intended_splits_and_literal_gold(self):
        cases = load_cases()
        self.assertEqual(len(cases), 40)
        self.assertEqual(Counter(case["split"] for case in cases), {"dev": 10, "holdout": 30})
        self.assertGreaterEqual(sum(len(case["expected"]) for case in cases), 35)
        self.assertTrue(any(not case["expected"] for case in cases))


if __name__ == "__main__":
    unittest.main()
