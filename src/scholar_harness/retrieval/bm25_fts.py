"""用 SQLite 保存块元数据与 FTS5 索引，支持 BM25 检索、精确查找和邻近阅读。"""

from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
from typing import Sequence

from .types import ChunkRecord, ScoredChunk


def sanitize_fts_query(query: str, *, use_or: bool = False) -> str:
    """把 Unicode 词项逐个加引号，避免用户输入被当成 FTS5 运算符或语法。

    去重后最多保留 64 项；先用 AND 严格匹配，OR 召回回退会去除布尔词及常见停用词。"""
    tokens = list(dict.fromkeys(re.findall(r"[^\W_]+", query, re.UNICODE)))[:64]
    if use_or:
        stopwords = {"and", "or", "not", "near", "a", "an", "the", "in", "of", "to", "is", "for"}
        tokens = [t for t in tokens if t.casefold() not in stopwords]
    return (" OR " if use_or else " AND ").join(f'"{token}"' for token in tokens)


def metadata_clause(paper_ids=None, section_types=None, *, prefix=""):
    """构造参数化的论文/章节过滤条件；None 表示不限，空列表表示不匹配任何记录。"""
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
    """维护同库的块元数据表与全文索引，两表通过 rowid 一一对应。"""
    def __init__(self, index_dir: str | Path):
        """只保存索引路径，实际建表和读取时再建立连接。"""
        self.path = Path(index_dir) / "fts_index.sqlite"

    def _connect(self):
        """为当前操作创建连接，并让查询行能按列名读取。"""
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def build(self, chunks: Sequence[ChunkRecord]) -> None:
        """在同一事务内清空并重建元数据与 FTS5 内容，保持两表 rowid 对齐。"""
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
                # 显式复用元数据行的 rowid，检索时才能准确关联回原始块。
                conn.execute("INSERT INTO chunks_fts(rowid, title, section_path, text) VALUES (?, ?, ?, ?)",
                    (cursor.lastrowid, chunk.title, chunk.section_path, chunk.text))

    @staticmethod
    def _record(row) -> ChunkRecord:
        """还原元数据 JSON 并验证为标准原文块。"""
        data = dict(row)
        data["metadata"] = json.loads(data["metadata"])
        return ChunkRecord.model_validate(data)

    def all_chunks(self, paper_ids=None, section_types=None) -> list[ChunkRecord]:
        """按论文、块顺序和 ID 稳定读取，可作为稠密索引加载与阅读工具的数据源。"""
        clause, params = metadata_clause(paper_ids, section_types)
        with closing(self._connect()) as conn, conn:
            sql = "SELECT * FROM chunks_meta WHERE 1" + clause + " ORDER BY paper_id, chunk_index, chunk_id"
            rows = conn.execute(sql, params).fetchall()
        return [self._record(row) for row in rows]

    def search(self, query: str, top_k=25, paper_ids=None, section_types=None) -> list[ScoredChunk]:
        """先做 AND 检索，不足 Top-K 时改用统一 OR 表达式重算；返回分数与名次。"""
        expression = sanitize_fts_query(query)
        if not expression:
            return []
        clause, params = metadata_clause(paper_ids, section_types, prefix="m.")
        sql = ("SELECT m.*, bm25(chunks_fts) AS fts_score FROM chunks_fts "
               "JOIN chunks_meta m ON m.rowid = chunks_fts.rowid "
               "WHERE chunks_fts MATCH ?" + clause + " ORDER BY fts_score, m.chunk_id LIMIT ?")
        with closing(self._connect()) as conn, conn:
            rows = conn.execute(sql, [expression, *params, top_k]).fetchall()
            # 回退时用同一 OR 表达式重算全部候选，不混用 AND/OR 两种尺度的分数。
            if len(rows) < top_k:
                fallback = sanitize_fts_query(query, use_or=True)
                if fallback and fallback != expression:
                    rows = conn.execute(sql, [fallback, *params, top_k]).fetchall()
        # SQLite BM25 值越小越相关；取负号后统一成分数越大越好。
        return [ScoredChunk(**self._record(row).model_dump(), final_score=-row["fts_score"],
                            bm25_score=-row["fts_score"], bm25_rank=rank)
                for rank, row in enumerate(rows[:top_k], 1)]

    def read_doc_window(self, paper_id: str, chunk_id: str, before=1, after=2) -> list[ChunkRecord]:
        """在同一论文的有序块中定位锚点，再取前后邻近块，避免跨论文拼接。"""
        chunks = self.all_chunks(paper_ids=[paper_id])
        for index, chunk in enumerate(chunks):
            if chunk.chunk_id == chunk_id:
                return chunks[max(0, index - before): index + after + 1]
        return []

    def list_paper_sections(self, paper_id: str) -> list[dict]:
        """按首次出现顺序汇总章节、首块 ID 与块数，供模型先看目录再精读。"""
        sections = {}
        for chunk in self.all_chunks(paper_ids=[paper_id]):
            key = (chunk.section_path, chunk.section_type)
            if key not in sections:
                sections[key] = dict(section_path=chunk.section_path, section_type=chunk.section_type,
                                     first_chunk_id=chunk.chunk_id, chunk_count=0)
            sections[key]["chunk_count"] += 1
        return list(sections.values())

    def grep_docs(self, pattern: str, paper_ids=None, is_regex=False, max_hits=20) -> list[ChunkRecord]:
        """按原文精确子串或正则搜索，补足向量检索对公式、缩写和特定数值的弱项。"""
        if not pattern:
            return []
        regex = re.compile(pattern) if is_regex else None
        result = []
        for chunk in self.all_chunks(paper_ids=paper_ids):
            if (regex.search(chunk.text) if regex else pattern in chunk.text):
                result.append(chunk)
                if len(result) >= max_hits:
                    break
        return result
