from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from investigai import OpenAIAgent, extract_claims

CASES_PATH = Path(__file__).with_name("cases.jsonl")


def load_cases(path: Path = CASES_PATH) -> list[dict[str, Any]]:
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    seen: set[str] = set()
    for case in cases:
        if set(case) != {"id", "split", "category", "title", "text", "expected"}:
            raise ValueError(f"Caso com campos inválidos: {case.get('id', '<sem id>')}")
        if case["id"] in seen or case["split"] not in {"dev", "holdout"}:
            raise ValueError(f"ID ou split inválido: {case['id']}")
        seen.add(case["id"])
        if not all(isinstance(case[key], str) and case[key].strip() for key in ("id", "category", "title", "text")):
            raise ValueError(f"Texto ou metadado vazio: {case['id']}")
        if not isinstance(case["expected"], list):
            raise ValueError(f"Gabarito inválido: {case['id']}")
        for item in case["expected"]:
            if set(item) != {"source", "claim", "quote"} or not all(
                isinstance(item[key], str) and item[key].strip() for key in ("source", "claim", "quote")
            ):
                raise ValueError(f"Alegação inválida: {case['id']}")
            if item["quote"] not in case["text"] or item["source"] not in item["quote"] or item["claim"] not in item["quote"]:
                raise ValueError(f"Fonte, afirmação ou trecho não são literais: {case['id']}")
    return cases


def normalize(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().rstrip(".,;: ").casefold()


def pairs(items: list[dict[str, Any]], *, predicted: bool) -> set[tuple[str, str]]:
    if predicted:
        return {(normalize(item["fonte"]["nome"]), normalize(item["afirmacao"])) for item in items}
    return {(normalize(item["source"]), normalize(item["claim"])) for item in items}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Avalia a extração de afirmações com fonte explícita.")
    parser.add_argument("--validate", action="store_true", help="Valida o corpus sem chamar a API.")
    parser.add_argument("--split", choices=["dev", "holdout", "all"], default="dev")
    parser.add_argument("--case", help="Roda um caso específico, independentemente do split.")
    parser.add_argument("--limit", type=int, help="Limita o número de casos e chamadas à API.")
    parser.add_argument("--report", type=Path, help="Salva resultados detalhados em JSON.")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit deve ser maior que zero")

    cases = load_cases()
    if args.validate:
        print(f"Corpus válido: {len(cases)} textos, {sum(len(case['expected']) for case in cases)} alegações no gabarito.")
        return 0

    selected = [case for case in cases if case["id"] == args.case] if args.case else [
        case for case in cases if args.split == "all" or case["split"] == args.split
    ]
    if args.limit is not None:
        selected = selected[:args.limit]
    if not selected:
        parser.error("Nenhum caso selecionado")

    agent = OpenAIAgent()
    rows: list[dict[str, Any]] = []
    totals = {"tp": 0, "fp": 0, "fn": 0, "errors": 0, "empty_correct": 0}
    for case in selected:
        try:
            actual = extract_claims(case["text"], agent=agent)["afirmacoes"]
            error = None
        except (ValueError, TypeError) as exc:
            actual = []
            error = str(exc)
            totals["errors"] += 1
        expected_pairs = pairs(case["expected"], predicted=False)
        actual_pairs = pairs(actual, predicted=True)
        tp = len(expected_pairs & actual_pairs) if error is None else 0
        fp = len(actual_pairs - expected_pairs) if error is None else 0
        fn = len(expected_pairs - actual_pairs) if error is None else len(expected_pairs)
        totals["tp"] += tp
        totals["fp"] += fp
        totals["fn"] += fn
        if not expected_pairs and not actual_pairs and error is None:
            totals["empty_correct"] += 1
        rows.append({"id": case["id"], "tp": tp, "fp": fp, "fn": fn, "error": error, "actual": actual})
        print(f"{case['id']}: TP={tp} FP={fp} FN={fn}" + (f" ERRO={error}" if error else ""))

    precision = totals["tp"] / (totals["tp"] + totals["fp"]) if totals["tp"] + totals["fp"] else None
    recall = totals["tp"] / (totals["tp"] + totals["fn"]) if totals["tp"] + totals["fn"] else None
    summary = {"cases": len(selected), **totals, "precision": precision, "recall": recall}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({"summary": summary, "results": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if totals["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
