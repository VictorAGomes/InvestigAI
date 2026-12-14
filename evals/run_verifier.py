"""Avalia o verificador sozinho: o documento é fixo, para o resultado não depender da busca.

    python -m evals.run_verifier [--repeat 3] [--report data/relatorio-verificador.json]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from investigai.agents.claim_verifier import ClaimVerifier
from investigai.contracts import SourceCandidate, SourceResearchRequest, SourceResearchResult
from investigai.web import WebFetcher

CASES_PATH = Path(__file__).with_name("verify_cases.jsonl")
_CAMARA = "https://www2.camara.leg.br/legin/fed/"
DOCUMENTS = {
    "constituicao": ("Constituição Federal de 1988",
                     _CAMARA + "consti/1988/constituicao-1988-5-outubro-1988-322142-publicacaooriginal-1-pl.html"),
    "eca": ("Estatuto da Criança e do Adolescente",
            _CAMARA + "lei/1990/lei-8069-13-julho-1990-372211-normaatualizada-pl.html"),
    "lgpd": ("Lei Geral de Proteção de Dados",
             _CAMARA + "lei/2018/lei-13709-14-agosto-2018-787077-publicacaooriginal-156212-pl.html"),
    "dudh": ("Declaração Universal dos Direitos Humanos",
             "https://www.unicef.org/brazil/declaracao-universal-dos-direitos-humanos"),
}


class CachedFetcher(WebFetcher):
    def __init__(self):
        super().__init__()
        self.pages = {}

    def fetch(self, url):
        if url not in self.pages:
            self.pages[url] = super().fetch(url)
        return self.pages[url]


def load_cases(path: Path = CASES_PATH) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Avalia o verificador com documentos fixos.")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)

    fetcher = CachedFetcher()
    verifier = ClaimVerifier(fetcher)
    rows = []
    for run in range(1, args.repeat + 1):
        for case in load_cases():
            name, url = DOCUMENTS[case["doc"]]
            quote = f"Segundo a {name}, {case['claim']}."
            request = SourceResearchRequest(case["id"], case["id"], case["id"], name, "documento", None,
                                            case["claim"], quote, quote)
            research = SourceResearchResult(case["id"], "ENCONTRADA", (SourceCandidate(url, name),))
            start = perf_counter()
            result = verifier.verify(request, research)
            row = {"id": case["id"], "run": run, "expected": case["expected"], "actual": result.verdict,
                   "seconds": round(perf_counter() - start, 1), **asdict(result)}
            rows.append(row)
            print(f"[{run}/{args.repeat}] {case['id']}: esperado={'|'.join(case['expected'])} "
                  f"obtido={result.verdict}", flush=True)

    comparer = verifier.comparer
    summary = {
        "cases": len(rows) // args.repeat,
        "runs": args.repeat,
        "correct": sum(r["actual"] in r["expected"] for r in rows),
        "total": len(rows),
        "false_supported": sum(r["actual"] == "SUSTENTADA" and "SUSTENTADA" not in r["expected"] for r in rows),
        "llm_calls": comparer.calls,
        "tokens_in": comparer.tokens_in,
        "tokens_out": comparer.tokens_out,
        "seconds": round(sum(r["seconds"] for r in rows), 1),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({"summary": summary, "results": rows}, ensure_ascii=False, indent=2),
                               encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
