"""Avalia o agente de fontes na web real.

    python -m evals.run_sources [--case src-01] [--report data/relatorio-fontes.json]

O gabarito diz só se o documento original deveria ser localizado. A web muda: registre a data do resultado.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from investigai.agents.source_researcher import SourceAgent
from investigai.contracts import SourceResearchRequest

CASES_PATH = Path(__file__).with_name("source_cases.jsonl")
STATUSES = {"ENCONTRADA", "NAO_ENCONTRADA", "INCONCLUSIVA"}
FIELDS = {"id", "split", "category", "source_name", "source_type", "claim", "expected", "reference"}


def load_cases(path: Path = CASES_PATH) -> list[dict[str, Any]]:
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for case in cases:
        if set(case) != FIELDS or case["expected"] not in STATUSES:
            raise ValueError(f"Caso inválido: {case.get('id', '<sem id>')}")
    return cases


def reference_ok(case: dict[str, Any], urls: list[str]) -> bool | None:
    """A primeira referência é o documento original? None quando o caso não espera referência."""
    if not case["reference"]:
        return None
    return bool(urls) and any(part in urls[0].casefold() for part in case["reference"])


def to_request(case: dict[str, Any]) -> SourceResearchRequest:
    quote = f"Segundo {case['source_name']}, {case['claim']}."
    return SourceResearchRequest(
        document_id=case["id"], attribution_id=case["id"], source_id=case["id"],
        source_name=case["source_name"], source_type=case["source_type"], cited_url=None,
        claim=case["claim"], quote=quote, article_text=quote,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Avalia o agente de fontes na web real.")
    parser.add_argument("--case")
    parser.add_argument("--split", choices=["dev", "holdout", "all"], default="dev")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    cases = [c for c in load_cases()
             if (c["id"] == args.case if args.case else args.split in ("all", c["split"]))]
    if not cases:
        parser.error("Nenhum caso selecionado")

    agent = SourceAgent()
    rows: list[dict[str, Any]] = []
    for case in cases:
        result = agent.research(to_request(case))
        trace = agent.traces[-1]
        urls = [c.url for c in result.candidates]
        right = reference_ok(case, urls) if result.status == "ENCONTRADA" else None
        rows.append({
            "id": case["id"], "expected": case["expected"], "actual": result.status,
            "note": result.note, "candidates": urls, "reference_ok": right,
            "trace": asdict(trace),
        })
        print(f"{case['id']}: esperado={case['expected']} obtido={result.status} "
              f"referencia_certa={right} ({trace.seconds}s, {trace.llm_calls} chamadas)", flush=True)

    wrong_found = sum(r["actual"] == "ENCONTRADA" and r["expected"] != "ENCONTRADA" for r in rows)
    summary = {
        "cases": len(rows),
        "correct": sum(r["actual"] == r["expected"] for r in rows),
        "false_found": wrong_found,
        "found": sum(r["actual"] == "ENCONTRADA" for r in rows),
        "found_with_right_reference": sum(r["reference_ok"] is True for r in rows),
        "llm_calls": sum(r["trace"]["llm_calls"] for r in rows),
        "tokens_in": sum(r["trace"]["tokens_in"] for r in rows),
        "tokens_out": sum(r["trace"]["tokens_out"] for r in rows),
        "seconds": round(sum(r["trace"]["seconds"] for r in rows), 1),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({"summary": summary, "results": rows}, ensure_ascii=False, indent=2),
                               encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
