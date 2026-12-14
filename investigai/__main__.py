from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agents.claim_verifier import ClaimVerifier
from .agents.multi_researcher import MultiSourceAgent
from .agents.single_researcher import SingleSourceAgent
from .agents.source_researcher import SourceAgent
from .database import DEFAULT_DB, list_sources, save_extraction
from .extractor import claims_json, extract
from .pipeline import process_news


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Relaciona fontes citadas às afirmações de uma notícia.")
    parser.add_argument("command", nargs="?", choices=["extrair", "fontes"], default="extrair")
    parser.add_argument("--file", type=Path, help="Arquivo UTF-8 com a notícia; sem ele, usa stdin.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="Caminho da base SQLite.")
    parser.add_argument("--no-save", action="store_true", help="Não grava a extração na base.")
    parser.add_argument("--buscar-fontes", action="store_true",
                        help="Depois de extrair, procura o documento original de cada fonte na web.")
    parser.add_argument("--arquitetura", choices=["workflow", "unico", "multiagente"], default="workflow",
                        help="Como o agente de fontes decide os passos (com --buscar-fontes).")
    parser.add_argument("--verificar", action="store_true",
                        help="Busca as fontes e compara cada afirmação com o documento original.")
    args = parser.parse_args(argv)
    args.buscar_fontes = args.buscar_fontes or args.verificar

    try:
        if args.command == "fontes":
            result: object = {"fontes": list_sources(args.db)}
        else:
            text = args.file.read_text(encoding="utf-8") if args.file else sys.stdin.read()
            if args.buscar_fontes:
                agents = {"workflow": SourceAgent, "unico": SingleSourceAgent,
                          "multiagente": MultiSourceAgent}
                agent = agents[args.arquitetura]()
                result = process_news(text, source_agent=agent,
                                      verifier=ClaimVerifier() if args.verificar else None, db_path=args.db,
                                      persist=not args.no_save)
            else:
                extraction = extract(text)
                if not args.no_save:
                    save_extraction(text, extraction, args.db)
                result = claims_json(text, extraction)
    except (OSError, ValueError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 1

    if args.buscar_fontes and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # trechos de páginas podem ter caracteres fora do cp1252
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
