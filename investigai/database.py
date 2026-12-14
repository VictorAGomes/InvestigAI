from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from .contracts import SourceCandidate, SourceResearchRequest, SourceResearchResult, VerificationResult
from .identity import attribution_id, document_id, source_id

DEFAULT_DB = Path("data/investigai.sqlite3")


def connect(path: str | Path = DEFAULT_DB) -> sqlite3.Connection:
    db_path = Path(path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY,
            text TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS sources (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            kind TEXT NOT NULL,
            cited_url TEXT,
            verified_url TEXT,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS attributions (
            id INTEGER PRIMARY KEY,
            document_id TEXT NOT NULL REFERENCES documents(id),
            source_id TEXT NOT NULL REFERENCES sources(id),
            claim TEXT NOT NULL,
            quote TEXT NOT NULL,
            start_offset INTEGER NOT NULL,
            end_offset INTEGER NOT NULL,
            UNIQUE(document_id, source_id, claim, quote)
        );
        CREATE INDEX IF NOT EXISTS idx_attributions_document ON attributions(document_id);
        CREATE INDEX IF NOT EXISTS idx_attributions_source ON attributions(source_id);
        CREATE TABLE IF NOT EXISTS source_research (
            attribution_row_id INTEGER PRIMARY KEY REFERENCES attributions(id) ON DELETE CASCADE,
            attribution_id TEXT NOT NULL UNIQUE,
            status TEXT NOT NULL CHECK(status IN ('ENCONTRADA', 'NAO_ENCONTRADA', 'INCONCLUSIVA')),
            note TEXT,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS source_candidates (
            id INTEGER PRIMARY KEY,
            attribution_row_id INTEGER NOT NULL REFERENCES source_research(attribution_row_id) ON DELETE CASCADE,
            url TEXT NOT NULL,
            title TEXT NOT NULL,
            excerpt TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_source_candidates_research
            ON source_candidates(attribution_row_id);
        CREATE TABLE IF NOT EXISTS claim_verification (
            attribution_row_id INTEGER PRIMARY KEY REFERENCES attributions(id) ON DELETE CASCADE,
            attribution_id TEXT NOT NULL UNIQUE,
            verdict TEXT NOT NULL CHECK(verdict IN
                ('SUSTENTADA', 'DISTORCIDA', 'CONTRADITA', 'NAO_VERIFICAVEL')),
            evidence_url TEXT,
            excerpt TEXT,
            differences TEXT NOT NULL,
            note TEXT,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
    """)
    return connection


def save_extraction(text: str, result: dict[str, Any], path: str | Path = DEFAULT_DB) -> None:
    """Persiste resultados produzidos por extractor.extract."""
    document = document_id(text)
    if result.get("documento_id") != document:
        raise ValueError("O identificador do resultado não corresponde ao texto.")
    with closing(connect(path)) as connection, connection:
        connection.execute(
            "INSERT OR IGNORE INTO documents(id, text) VALUES (?, ?)",
            (document, text),
        )
        for source in result["fontes"]:
            name = source["nome"]
            kind = source["tipo"]
            url = source["url_citada"]
            if name not in text or (url is not None and url not in text):
                raise ValueError("A fonte ou URL não aparece no texto recebido.")
            sid = source_id(document, name, kind, url)
            connection.execute(
                "INSERT OR IGNORE INTO sources(id, name, kind, cited_url) VALUES (?, ?, ?, ?)",
                (sid, name, kind, url),
            )
            for attribution in source["atribuicoes"]:
                quote = attribution["trecho"]
                claim = attribution["afirmacao"]
                start = text.find(quote)
                if start < 0 or name not in quote or claim not in quote:
                    raise ValueError("O trecho deve aparecer no texto e conter a fonte e a afirmação.")
                connection.execute("""
                    INSERT OR IGNORE INTO attributions
                        (document_id, source_id, claim, quote, start_offset, end_offset)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (
                    document, sid, claim,
                    quote, start, start + len(quote),
                ))


def save_source_research(
    request: SourceResearchRequest,
    result: SourceResearchResult,
    path: str | Path = DEFAULT_DB,
) -> None:
    """Salva referências candidatas de uma atribuição já persistida."""
    expected = attribution_id(request.document_id, request.source_id, request.claim, request.quote)
    if result.attribution_id != request.attribution_id or request.attribution_id != expected:
        raise ValueError("O resultado de pesquisa não corresponde à atribuição.")
    with closing(connect(path)) as connection, connection:
        row = connection.execute("""
            SELECT id FROM attributions
            WHERE document_id = ? AND source_id = ? AND claim = ? AND quote = ?
        """, (request.document_id, request.source_id, request.claim, request.quote)).fetchone()
        if row is None:
            raise ValueError("Salve a extração antes da pesquisa de fontes.")
        row_id = row[0]
        connection.execute("""
            INSERT INTO source_research(attribution_row_id, attribution_id, status, note)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(attribution_row_id) DO UPDATE SET
                status = excluded.status,
                note = excluded.note,
                updated_at = CURRENT_TIMESTAMP
        """, (row_id, request.attribution_id, result.status, result.note))
        connection.execute("DELETE FROM source_candidates WHERE attribution_row_id = ?", (row_id,))
        # um veredito feito sobre a pesquisa anterior deixa de valer
        connection.execute("DELETE FROM claim_verification WHERE attribution_row_id = ?", (row_id,))
        connection.executemany("""
            INSERT INTO source_candidates(attribution_row_id, url, title, excerpt)
            VALUES (?, ?, ?, ?)
        """, [
            (row_id, candidate.url, candidate.title, candidate.excerpt)
            for candidate in result.candidates
        ])


def save_verification(
    request: SourceResearchRequest,
    result: VerificationResult,
    path: str | Path = DEFAULT_DB,
) -> None:
    """Salva o veredito de uma atribuição já persistida."""
    if result.attribution_id != request.attribution_id:
        raise ValueError("O veredito não corresponde à atribuição.")
    with closing(connect(path)) as connection, connection:
        row = connection.execute("""
            SELECT id FROM attributions
            WHERE document_id = ? AND source_id = ? AND claim = ? AND quote = ?
        """, (request.document_id, request.source_id, request.claim, request.quote)).fetchone()
        if row is None:
            raise ValueError("Salve a extração antes da verificação.")
        connection.execute("""
            INSERT OR REPLACE INTO claim_verification
                (attribution_row_id, attribution_id, verdict, evidence_url, excerpt, differences, note)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (row[0], result.attribution_id, result.verdict, result.evidence_url, result.excerpt,
              json.dumps(result.differences), result.note))


def load_verification(attribution: str, path: str | Path = DEFAULT_DB) -> VerificationResult | None:
    with closing(connect(path)) as connection:
        row = connection.execute("""
            SELECT verdict, evidence_url, excerpt, differences, note
            FROM claim_verification WHERE attribution_id = ?
        """, (attribution,)).fetchone()
    if row is None:
        return None
    return VerificationResult(attribution, row[0], row[1], row[2], tuple(json.loads(row[3])), row[4])


def load_source_research(
    attribution: str,
    path: str | Path = DEFAULT_DB,
) -> SourceResearchResult | None:
    """Lê um resultado persistido pelo ID estável da atribuição."""
    with closing(connect(path)) as connection:
        row = connection.execute("""
            SELECT attribution_row_id, status, note
            FROM source_research WHERE attribution_id = ?
        """, (attribution,)).fetchone()
        if row is None:
            return None
        candidates = connection.execute("""
            SELECT url, title, excerpt FROM source_candidates
            WHERE attribution_row_id = ? ORDER BY id
        """, (row[0],)).fetchall()
    return SourceResearchResult(
        attribution_id=attribution,
        status=row[1],
        candidates=tuple(SourceCandidate(*candidate) for candidate in candidates),
        note=row[2],
    )


def list_sources(path: str | Path = DEFAULT_DB) -> list[dict[str, Any]]:
    with closing(connect(path)) as connection:
        rows = connection.execute("""
            SELECT s.id, s.name, s.kind, s.cited_url, s.verified_url,
                   COUNT(a.id) AS total_atribuicoes
            FROM sources AS s
            LEFT JOIN attributions AS a ON a.source_id = s.id
            GROUP BY s.id
            ORDER BY s.name COLLATE NOCASE
        """).fetchall()
    return [
        {
            "id": row[0], "nome": row[1], "tipo": row[2],
            "url_citada": row[3], "url_verificada": row[4],
            "total_atribuicoes": row[5],
        }
        for row in rows
    ]
