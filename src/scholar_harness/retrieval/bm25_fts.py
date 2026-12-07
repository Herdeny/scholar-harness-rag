"""Persistent SQLite metadata and syntax-safe FTS5 retrieval."""

from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
from typing import Sequence

from .types import ChunkRecord, ScoredChunk


def sanitize_fts_query(query: str, *, use_or: bool = False) -> str:
    """Treat every Unicode word as a literal, never as FTS query grammar.

    Cap token count to bound expression size. Boolean words are ordinary quoted
    tokens in the strict query; the recall fallback removes them and stopwords.
    """
    tokens = list(dict.fromkeys(re.findall(r"[^\W_]+", query, re.UNICODE)))[:64]
    if use_or:
        stopwords = {"and", "or", "not", "near", "a", "an", "the", "in", "of", "to", "is", "for"}
        tokens = [t for t in tokens if t.casefold() not in stopwords]
    return (" OR " if use_or else " AND ").join(f'"{token}"' for token in tokens)


def metadata_clause(paper_ids=None, section_types=None, *, prefix=""):
    clauses, params = [], []
    for column, values in (("paper_id", paper_ids), ("section_type", section_types)):
        if values is not None:
            if not values:
                clauses.append("0")
            else:
                clauses.append(f"{prefix}{column} IN ({','.join('?' for _ in values)})")
                params.extend(values)
    return (" AND " + " AND ".join(clauses) if clauses else ""), params


class BM25FTSIndex:
    def __init__(self, index_dir: str | Path):
        self.path = Path(index_dir) / "fts_index.sqlite"

    def _connect(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def build(self, chunks: Sequence[ChunkRecord]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS chunks_meta (
                chunk_id TEXT PRIMARY KEY, paper_id TEXT NOT NULL,
                title TEXT NOT NULL, section_path TEXT NOT NULL,
                section_type TEXT NOT NULL, chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL, table_id TEXT, metadata TEXT NOT NULL
            )""")
            conn.execute("""CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
                USING fts5(title, section_path, text, tokenize='unicode61')""")
            conn.execute("CREATE INDEX IF NOT EXISTS paper_chunk_order ON chunks_meta(paper_id, chunk_index)")
            conn.execute("CREATE INDEX IF NOT EXISTS section_type_index ON chunks_meta(section_type)")
            conn.execute("DELETE FROM chunks_fts")
            conn.execute("DELETE FROM chunks_meta")
            for chunk in chunks:
                cursor = conn.execute("INSERT INTO chunks_meta VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (chunk.chunk_id, chunk.paper_id, chunk.title, chunk.section_path,
                     chunk.section_type, chunk.chunk_index, chunk.text, chunk.table_id,
                     json.dumps(chunk.metadata, ensure_ascii=False)))
                conn.execute("INSERT INTO chunks_fts(rowid, title, section_path, text) VALUES (?, ?, ?, ?)",
                    (cursor.lastrowid, chunk.title, chunk.section_path, chunk.text))

    @staticmethod
    def _record(row) -> ChunkRecord:
        data = dict(row)
        data["metadata"] = json.loads(data["metadata"])
        return ChunkRecord.model_validate(data)

    def all_chunks(self, paper_ids=None, section_types=None) -> list[ChunkRecord]:
        clause, params = metadata_clause(paper_ids, section_types)
        with closing(self._connect()) as conn, conn:
            sql = "SELECT * FROM chunks_meta WHERE 1" + clause + " ORDER BY paper_id, chunk_index, chunk_id"
            rows = conn.execute(sql, params).fetchall()
        return [self._record(row) for row in rows]

    def search(self, query: str, top_k=25, paper_ids=None, section_types=None) -> list[ScoredChunk]:
        expression = sanitize_fts_query(query)
        if top_k <= 0 or not expression:
            return []
        clause, params = metadata_clause(paper_ids, section_types, prefix="m.")
        sql = ("SELECT m.*, bm25(chunks_fts) AS fts_score FROM chunks_fts "
               "JOIN chunks_meta m ON m.rowid = chunks_fts.rowid "
               "WHERE chunks_fts MATCH ?" + clause + " ORDER BY fts_score, m.chunk_id LIMIT ?")
        with closing(self._connect()) as conn, conn:
            rows = conn.execute(sql, [expression, *params, top_k]).fetchall()
            # Re-score all fallback candidates with the same OR expression so
            # the final BM25 scores remain comparable and monotonically sorted.
            if len(rows) < top_k:
                fallback = sanitize_fts_query(query, use_or=True)
                if fallback and fallback != expression:
                    rows = conn.execute(sql, [fallback, *params, top_k]).fetchall()
        return [ScoredChunk(**self._record(row).model_dump(), final_score=-row["fts_score"],
                            bm25_score=-row["fts_score"], bm25_rank=rank)
                for rank, row in enumerate(rows[:top_k], 1)]

    def read_doc_window(self, paper_id: str, chunk_id: str, before=1, after=2) -> list[ChunkRecord]:
        if before < 0 or after < 0:
            raise ValueError("before and after must be nonnegative")
        chunks = self.all_chunks(paper_ids=[paper_id])
        for index, chunk in enumerate(chunks):
            if chunk.chunk_id == chunk_id:
                return chunks[max(0, index - before): index + after + 1]
        return []

    def list_paper_sections(self, paper_id: str) -> list[dict]:
        sections = {}
        for chunk in self.all_chunks(paper_ids=[paper_id]):
            key = (chunk.section_path, chunk.section_type)
            if key not in sections:
                sections[key] = dict(section_path=chunk.section_path, section_type=chunk.section_type,
                                     first_chunk_id=chunk.chunk_id, chunk_count=0)
            sections[key]["chunk_count"] += 1
        return list(sections.values())

    def grep_docs(self, pattern: str, paper_ids=None, is_regex=False, max_hits=20) -> list[ChunkRecord]:
        if max_hits <= 0 or not pattern:
            return []
        try:
            regex = re.compile(pattern) if is_regex else None
        except re.error as exc:
            raise ValueError(f"Invalid regular expression: {exc}") from exc
        result = []
        for chunk in self.all_chunks(paper_ids=paper_ids):
            if (regex.search(chunk.text) if regex else pattern in chunk.text):
                result.append(chunk)
                if len(result) >= max_hits:
                    break
        return result
