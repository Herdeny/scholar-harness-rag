"""多源原子工具：复用检索与只读 SQL 服务，统一引用、观测账本和函数调用接口。

工具只负责一次取证，不在内部改写问题或循环重试；下一步探索由 Harness 决定。
文档先检索/看目录再读窗口，表格先筛目录再读结构，避免一次返回整个知识库。
"""

import re
from time import perf_counter

from scholar_harness.contracts import SQLQueryResult
from scholar_harness.db.sqlite_runner import validate_readonly_sql


def supplied_evidence(question):
    """展开题面明确给出的两份材料；保留受控来源，不能冒充底库检索结果。

    边界冲突题的来源 A/B 是用户提供的待核对材料。此处只登记可见文本，
    不读取 gold 或 metadata，也不宣称材料已经通过事实核验。
    """
    match = re.search(r"\n来源 A \[([^\]\s]+)\]：(.*?)\n来源 B \[([^\]\s]+)\]：(.*)", question, re.S)
    if not match:
        return {}
    return {"origin": "user_supplied", "verified_facts": [
        {"source_id": match[1], "claim": match[2], "snippet": match[2]},
        {"source_id": match[3], "claim": match[4], "snippet": match[4]}]}


class MultiSourceToolbox:
    """把六个原子方法包装为 JSON 结果，并记录当前问题实际暴露的证据标识。"""

    def __init__(self, retrieval, sql_runner=None, *, dataset=None, enable_crag=True):
        """接收已有服务；QASPER 等纯文档数据集可省略 sql_runner。"""
        self.retrieval = retrieval
        self.sql_runner = sql_runner
        self.dataset = dataset
        self.enable_crag = enable_crag
        self.sql_namespace = ""
        self.seen_chunk_ids: set[str] = set()
        self.seen_sql_refs: dict[str, dict] = {}
        self._sql_counter = 0

    @property
    def has_sql(self) -> bool:
        """说明当前数据集是否提供结构化查询能力。"""
        return self.sql_runner is not None

    def reset_turn(self, *, sql_namespace="") -> None:
        """新问题开始时清空观测账本，SQL 引用重新从 sql:q1 编号。"""
        self.seen_chunk_ids.clear()
        self.seen_sql_refs.clear()
        self._sql_counter = 0
        self.sql_namespace = sql_namespace

    def _doc_hit(self, chunk) -> dict:
        """从原文块提取简洁证据；登记 ID 并生成可由核验器检查的引用。"""
        self.seen_chunk_ids.add(chunk.chunk_id)
        return {"chunk_id": chunk.chunk_id, "paper_id": chunk.paper_id,
                "section_path": chunk.section_path, "text": chunk.text,
                "citation": f"[doc:{chunk.chunk_id}]"}

    def search_docs(self, query: str, paper_ids: list[str] | None = None,
                    section_types: list[str] | None = None, top_k: int = 5) -> dict:
        """混合召回、精排并过滤，保留丢弃原因和低置信改写提示供 Trace 使用。"""
        result = self.retrieval.search_docs(query, paper_ids=paper_ids,
            section_types=section_types, top_k=top_k, mode="hybrid_rerank", enable_crag=self.enable_crag)
        hits = [dict(self._doc_hit(hit), title=hit.title, section_type=hit.section_type,
                     rerank_score=hit.rerank_score, relevance_grade=hit.relevance_grade)
                for hit in result.hits]
        # 被过滤块只用于审计：没有提供正文，不登记为可引用的文档证据。
        return {"hits": hits, "filtered_out": [hit.model_dump(mode="json") for hit in result.filtered_out],
                "low_confidence_signal": result.low_confidence_signal,
                "rewrite_hint": result.rewrite_hint, "total_latency_ms": result.total_latency_ms}

    def grep_docs(self, pattern: str, paper_ids: list[str] | None = None,
                  is_regex: bool = False, max_hits: int = 10) -> dict:
        """精确查找公式、超参或缩写，返回命中原文与引用；支持正则表达式。"""
        hits = self.retrieval.grep_docs(pattern, paper_ids=paper_ids,
                                        is_regex=is_regex, max_hits=max_hits)
        return {"hits": [self._doc_hit(hit) for hit in hits]}

    def list_paper_sections(self, paper_id: str) -> dict:
        """仅披露目录、各节首块与块数，让模型选择下一步阅读的锚点。"""
        sections = self.retrieval.list_paper_sections(paper_id)
        self.seen_chunk_ids.update(section["first_chunk_id"] for section in sections)
        return {"paper_id": paper_id, "sections": sections}

    def read_doc_window(self, paper_id: str, chunk_id: str,
                        before: int = 1, after: int = 2) -> dict:
        """围绕同一论文的命中锚点读取有限邻块，不把整篇正文放入上下文。"""
        chunks = self.retrieval.read_doc_window(paper_id, chunk_id, before=before, after=after)
        return {"paper_id": paper_id, "chunk_id": chunk_id,
                "chunks": [self._doc_hit(chunk) for chunk in chunks]}

    @staticmethod
    def _no_database() -> dict:
        """为纯文档数据集返回可操作的中文提示。"""
        return {"ok": False, "error_type": "no_database",
                "diagnostic_hint": "当前数据集无 SQLite 结构化数据库，请改用文档检索工具。"}

    def inspect_schema(self, table_names: list[str] | None = None,
                       keyword: str | None = None, limit: int = 8, sample_rows: int = 2) -> dict:
        """返回列、行数、建表语句和样例；HybridQA 先按目录关键词选择少量实体表。

        显式指定表名时直接查看这些表；普通小库没有 tables_meta，沿用执行器的完整概览。
        table_matches 保留目录标题与实体表名的映射，帮助模型继续构造 JOIN 或精确查询。
        """
        if not self.has_sql:
            return self._no_database()
        matches = []
        if table_names is None:
            catalog = self.sql_runner.query_sql(
                "SELECT name FROM sqlite_schema WHERE type='table' AND name='tables_meta'")
            if not catalog.ok:
                return catalog.model_dump(mode="json")
            if catalog.rows:
                # 只查询目录的前 limit 条匹配结果，不先 inspect_schema 全库数百张表。
                text = "lower(coalesce(title,'') || ' ' || coalesce(section_title,'') || ' ' || " \
                       "coalesce(intro,'') || ' ' || coalesce(headers_json,'') || ' ' || " \
                       "table_id || ' ' || sql_table_name)"
                terms = list(dict.fromkeys(re.findall(r"\w+", (keyword or "").lower())))
                # \w+ 只保留字母、数字和下划线，词项不含引号，不能变成 SQL 语法。
                score = " + ".join(
                    f"CASE WHEN instr({text}, '{term}') > 0 THEN 1 ELSE 0 END"
                    for term in terms) or "0"
                query = (f"SELECT *, ({score}) AS lexical_score FROM tables_meta "
                         + (f"WHERE ({score}) > 0 " if terms else "")
                         + f"ORDER BY lexical_score DESC, sql_table_name LIMIT {limit}")
                selected = self.sql_runner.query_sql(query)
                if not selected.ok:
                    return selected.model_dump(mode="json")
                matches = selected.rows
                table_names = [row["sql_table_name"] for row in matches]
        schemas = self.sql_runner.inspect_schema(table_names=table_names, sample_rows=sample_rows)
        return {"ok": True, "tables": [schema.model_dump(mode="json") for schema in schemas],
                "table_matches": matches}

    def query_sql(self, sql: str) -> dict:
        """校验单条只读 SQL 并返回结果/自愈诊断；每次尝试都有顺序引用和完整观测记录。

        先移除模型常用的 Markdown SQL 围栏。安全 Hook 禁止 EXPLAIN、写入和管理语句；
        执行器继续提供 mode=ro 兜底，以及语法/列名错误或空结果的 schema_context 与提示。
        """
        if not self.has_sql:
            return self._no_database()
        started = perf_counter()
        sql = sql.strip()
        fenced = re.fullmatch(r"```(?:sql)?\s*\n?([\s\S]*?)\s*```", sql, flags=re.I)
        if fenced:
            sql = fenced.group(1).strip()
        try:
            validate_readonly_sql(sql, allow_explain=False)
        except ValueError as exc:
            # 安全拒绝也是一次观测，但不会触达底层执行器，也不含可支持事实的查询行。
            result = SQLQueryResult(ok=False, sql=sql, error_type="forbidden_sql",
                error_message=str(exc), diagnostic_hint="请使用单条只读 SELECT 或 WITH ... SELECT 查询。",
                latency_ms=(perf_counter() - started) * 1000)
        else:
            result = self.sql_runner.query_sql(sql)
        self._sql_counter += 1
        sql_ref = f"sql:{self.sql_namespace}q{self._sql_counter}"
        output = dict(result.model_dump(mode="json"), sql_ref=sql_ref, citation=f"[{sql_ref}]")
        self.seen_sql_refs[sql_ref] = output
        return output

    def openai_tool_schemas(self, doc_only: bool = False) -> list[dict]:
        """返回标准 OpenAI 函数定义；纯文档模式仅公布四个文档工具。"""
        strings = {"type": ["array", "null"], "items": {"type": "string"}, "default": None}
        definitions = [
            ("search_docs", "混合检索论文证据，返回精排结果、CRAG 过滤记录和改写信号。", {
                "query": {"type": "string"}, "paper_ids": strings, "section_types": strings,
                "top_k": {"type": "integer", "minimum": 1, "default": 5}}, ["query"]),
            ("grep_docs", "精确字符串或正则查找公式、超参数和模型缩写。", {
                "pattern": {"type": "string"}, "paper_ids": strings,
                "is_regex": {"type": "boolean", "default": False},
                "max_hits": {"type": "integer", "minimum": 1, "default": 10}}, ["pattern"]),
            ("list_paper_sections", "先查看论文目录、各节首块 ID 和块数，再选择阅读位置。", {
                "paper_id": {"type": "string"}}, ["paper_id"]),
            ("read_doc_window", "按锚点读取同论文前后邻块，逐步展开正文上下文。", {
                "paper_id": {"type": "string"}, "chunk_id": {"type": "string"},
                "before": {"type": "integer", "minimum": 0, "default": 1},
                "after": {"type": "integer", "minimum": 0, "default": 2}}, ["paper_id", "chunk_id"]),
        ]
        if self.has_sql and not doc_only:
            definitions.extend([
                ("inspect_schema", "查看表结构与样例；多表目录先按 keyword 选择最多 limit 张表。", {
                    "table_names": strings, "keyword": {"type": ["string", "null"], "default": None},
                    "limit": {"type": "integer", "minimum": 1, "default": 8},
                    "sample_rows": {"type": "integer", "minimum": 0, "default": 2}}, []),
                ("query_sql", "执行单条只读 SELECT/WITH 查询，返回引用及报错或空结果的自愈提示。", {
                    "sql": {"type": "string"}}, ["sql"]),
            ])
        return [{"type": "function", "function": {"name": name, "description": description,
                 "parameters": {"type": "object", "properties": properties,
                                "required": required, "additionalProperties": False}}}
                for name, description, properties, required in definitions]

    def dispatch(self, name: str, arguments: dict | None = None) -> dict:
        """按固定白名单调用原子工具；未知名称返回结构化错误，不访问任意实例属性。"""
        tools = {"search_docs": self.search_docs, "grep_docs": self.grep_docs,
                 "list_paper_sections": self.list_paper_sections, "read_doc_window": self.read_doc_window,
                 "inspect_schema": self.inspect_schema, "query_sql": self.query_sql}
        if name not in tools:
            return {"ok": False, "error_type": "unknown_tool", "error_message": f"未知工具：{name}",
                    "diagnostic_hint": "请从 openai_tool_schemas 返回的工具名称中选择。"}
        # LLM 可能编造参数；回送可重试的诊断，避免中断整个 Harness 循环。
        try:
            return tools[name](**({} if arguments is None else arguments))
        except TypeError as exc:
            return {"ok": False, "error_type": "invalid_arguments", "error_message": str(exc),
                    "diagnostic_hint": f"工具 {name} 参数错误，请严格按工具定义传入允许的参数后重试。"}
