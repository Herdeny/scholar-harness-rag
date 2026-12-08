"""用真实本地检索/SQLite 与确定性打分替身验证六个工具，全程不调用云模型。"""

import inspect
import json
from pathlib import Path
import sqlite3
from unittest.mock import Mock

import numpy as np
import pytest

from scholar_harness.db import ReadOnlySQLiteRunner
from scholar_harness.retrieval import ChunkRecord, HybridRetrievalService
from scholar_harness.tools import MultiSourceToolbox


class LocalEncoder:
    """用小向量覆盖真实索引与融合路径，不下载模型或占用 GPU。"""

    cache_key = "atomic-tools-test-v1"

    def encode(self, texts):
        """按主题生成可复现向量；常数维度确保没有零向量。"""
        return np.array([[1.0, float("retrieval" in text.lower()), float("lambda" in text.lower())]
                         for text in texts], dtype=np.float32)


class LocalReranker:
    """让检索词出现在原文的块为高相关，其余为低相关，明确触发 CRAG 两个分支。"""

    def score(self, query, texts):
        """只对测试语料作确定性相关性判定。"""
        return [0.9 if query.lower() in text.lower() else 0.01 for text in texts]


@pytest.fixture
def retrieval(tmp_path):
    """构建两篇论文、多个章节和连续块，复用真实检索服务。"""
    rows = [
        ("p1", "Introduction", "intro", "Overview of evidence grounding."),
        ("p1", "Method", "method", "retrieval objective: L = L_ce + lambda * L_aux."),
        ("p1", "Method", "method", "retrieval uses lambda=0.5 and learning_rate=1e-4."),
        ("p1", "Experiments", "experiment", "Recall@5 reaches 0.8 in evaluation."),
        ("p1", "Limitations", "other", "Performance depends on corpus coverage."),
        ("p2", "Recipe", "other", "Cook pasta with lambda=0.7 as a literal label."),
    ]
    chunks = [ChunkRecord(chunk_id=f"{paper}#c{index}", paper_id=paper, title=f"Paper {paper}",
                          section_path=section, section_type=kind, chunk_index=index, text=text)
              for index, (paper, section, kind, text) in enumerate(rows)]
    source = tmp_path / "chunks.jsonl"
    source.write_text("\n".join(chunk.model_dump_json() for chunk in chunks), encoding="utf-8")
    return HybridRetrievalService(LocalEncoder(), LocalReranker()).build_or_load(source, tmp_path / "index")


@pytest.fixture
def sql_runner(tmp_path):
    """准备 Scholar-Bench 风格五表小库，供结构、限制与 SQL 自愈测试复用。"""
    path = tmp_path / "scholar.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE papers (paper_id TEXT PRIMARY KEY, title TEXT)")
        db.executemany("INSERT INTO papers VALUES (?, ?)", [("p1", "Retrieval"), ("p2", "Attention")])
        db.execute("CREATE TABLE models (model_id TEXT, name TEXT)")
        db.execute("CREATE TABLE datasets (dataset_id TEXT, name TEXT)")
        db.execute("CREATE TABLE metrics_results (paper_id TEXT, value REAL)")
        db.execute("CREATE TABLE citations (paper_id TEXT, cited_id TEXT)")
        db.execute("INSERT INTO metrics_results VALUES ('p1', 0.8)")
    return ReadOnlySQLiteRunner(path, max_rows=1)


@pytest.fixture
def toolbox(retrieval, sql_runner):
    """同时接入两类本地服务。"""
    return MultiSourceToolbox(retrieval, sql_runner, dataset="scholar_bench")


@pytest.fixture(params=["direct", "dispatch"])
def invoke(request):
    """同一行为测试分别经直接方法和函数调用分发入口执行。"""
    def call(toolbox, name, **arguments):
        if request.param == "dispatch":
            output = toolbox.dispatch(name, arguments)
        else:
            output = getattr(toolbox, name)(**arguments)
        # 工具结果应能原样写入 JSONL Trace 或作为函数响应发回模型。
        json.dumps(output, ensure_ascii=False, allow_nan=False)
        return output
    return call


def test_search_preserves_crag_and_citations(toolbox, invoke):
    """保留命中、过滤原因和低置信信号，并准确透传服务调用参数。"""
    toolbox.retrieval.search_docs = Mock(wraps=toolbox.retrieval.search_docs)
    result = invoke(toolbox, "search_docs", query="retrieval", paper_ids=["p1"],
                    section_types=["method"], top_k=1)
    toolbox.retrieval.search_docs.assert_called_once_with("retrieval", paper_ids=["p1"],
        section_types=["method"], top_k=1, mode="hybrid_rerank", enable_crag=True)
    assert len(result["hits"]) == 1
    hit = result["hits"][0]
    assert set(hit) == {"chunk_id", "paper_id", "title", "section_path", "section_type",
                        "text", "rerank_score", "relevance_grade", "citation"}
    assert hit["paper_id"] == "p1" and hit["section_type"] == "method"
    assert hit["citation"] == f"[doc:{hit['chunk_id']}]"
    assert hit["relevance_grade"] == "high" and hit["rerank_score"] == 0.9
    assert not result["low_confidence_signal"] and result["rewrite_hint"] is None
    assert toolbox.seen_chunk_ids == {hit["chunk_id"]}
    assert result["total_latency_ms"] > 0

    mixed = invoke(toolbox, "search_docs", query="retrieval")
    assert len(mixed["hits"]) == 2
    assert len(mixed["filtered_out"]) == 4
    assert all(item["reason"] == "below_crag_low_threshold" for item in mixed["filtered_out"])
    assert toolbox.seen_chunk_ids == {"p1#c1", "p1#c2"}


def test_search_all_low_relevance_requests_rewrite(toolbox, invoke):
    """没有可用正文时明确要求改写，过滤记录不会成为可引用证据。"""
    result = invoke(toolbox, "search_docs", query="absent-topic")
    assert result["hits"] == [] and len(result["filtered_out"]) == 6
    assert result["low_confidence_signal"] and result["rewrite_hint"]
    assert toolbox.seen_chunk_ids == set()


def test_grep_exact_formula_and_regex(toolbox, invoke):
    """字符串按字面匹配，正则保留符号含义；同时验证论文过滤与命中上限。"""
    exact = invoke(toolbox, "grep_docs", pattern="lambda=0.5", paper_ids=["p1"])
    assert [hit["chunk_id"] for hit in exact["hits"]] == ["p1#c2"]
    assert exact["hits"][0]["citation"] == "[doc:p1#c2]"
    assert set(exact["hits"][0]) == {"chunk_id", "paper_id", "section_path", "text", "citation"}
    formula = invoke(toolbox, "grep_docs", pattern="L = L_ce + lambda * L_aux.")
    assert [hit["chunk_id"] for hit in formula["hits"]] == ["p1#c1"]
    regex = invoke(toolbox, "grep_docs", pattern=r"lambda=0\.[57]", is_regex=True)
    assert [hit["chunk_id"] for hit in regex["hits"]] == ["p1#c2", "p2#c5"]
    limited = invoke(toolbox, "grep_docs", pattern="lambda", max_hits=1)
    assert len(limited["hits"]) == 1
    assert toolbox.seen_chunk_ids == {"p1#c1", "p1#c2", "p2#c5"}
    assert invoke(toolbox, "grep_docs", pattern="lambda", paper_ids=[]) == {"hits": []}


def test_progressive_sections_and_window(toolbox, invoke):
    """目录只披露章节锚点，窗口才展开指定邻块且不能越过论文边界。"""
    directory = invoke(toolbox, "list_paper_sections", paper_id="p1")
    assert directory["paper_id"] == "p1"
    assert [section["section_path"] for section in directory["sections"]] == [
        "Introduction", "Method", "Experiments", "Limitations"]
    assert directory["sections"][1]["first_chunk_id"] == "p1#c1"
    assert directory["sections"][1]["chunk_count"] == 2
    assert all("text" not in section for section in directory["sections"])
    assert toolbox.seen_chunk_ids == {"p1#c0", "p1#c1", "p1#c3", "p1#c4"}

    toolbox.reset_turn()
    window = invoke(toolbox, "read_doc_window", paper_id="p1", chunk_id="p1#c2", before=1, after=1)
    assert [chunk["chunk_id"] for chunk in window["chunks"]] == ["p1#c1", "p1#c2", "p1#c3"]
    assert all(chunk["citation"] == f"[doc:{chunk['chunk_id']}]" for chunk in window["chunks"])
    assert toolbox.seen_chunk_ids == {"p1#c1", "p1#c2", "p1#c3"}
    default_window = invoke(toolbox, "read_doc_window", paper_id="p1", chunk_id="p1#c2")
    assert len(default_window["chunks"]) == 4
    edge = invoke(toolbox, "read_doc_window", paper_id="p1", chunk_id="p1#c4", before=0, after=2)
    assert [chunk["chunk_id"] for chunk in edge["chunks"]] == ["p1#c4"]
    assert invoke(toolbox, "read_doc_window", paper_id="p2", chunk_id="p1#c2")["chunks"] == []
    assert invoke(toolbox, "list_paper_sections", paper_id="missing")["sections"] == []


def test_inspect_small_database(toolbox, invoke):
    """五表小库可整体概览，显式表名与样例行数仍精确透传。"""
    result = invoke(toolbox, "inspect_schema")
    assert result["ok"] and len(result["tables"]) == 5
    assert {table["table_name"] for table in result["tables"]} == {
        "papers", "models", "datasets", "metrics_results", "citations"}
    papers = next(table for table in result["tables"] if table["table_name"] == "papers")
    assert papers["row_count"] == 2 and "CREATE TABLE" in papers["create_sql"]
    assert papers["columns"][0]["primary_key"] and papers["sample_rows"] == [
        {"paper_id": "p1", "title": "Retrieval"}]
    selected = invoke(toolbox, "inspect_schema", table_names=["papers"], sample_rows=0)
    assert len(selected["tables"]) == 1 and selected["tables"][0]["sample_rows"] == []
    assert invoke(toolbox, "inspect_schema", table_names=[])["tables"] == []
    assert not toolbox.seen_sql_refs  # 结构发现不是模型提交的查询，不占 sql:qN 编号。


@pytest.fixture
def catalog_runner(tmp_path):
    """构造含 355 张实体表的 HybridQA 目录，验证渐进披露而非全库结构倾倒。"""
    path = tmp_path / "hybridqa.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE tables_meta (table_id TEXT, sql_table_name TEXT, title TEXT, "
                   "section_title TEXT, intro TEXT, headers_json TEXT, row_count INTEGER)")
        for index in range(355):
            name = f"tbl_{index:03d}"
            db.execute(f'CREATE TABLE "{name}" (name TEXT, score REAL)')
            db.execute(f'INSERT INTO "{name}" VALUES (?, ?)', ("example", index / 355))
            title = "Retrieval leaderboard" if index in (200, 354) else "Sports results"
            intro = "agent experiment" if index == 354 else "record"
            db.execute("INSERT INTO tables_meta VALUES (?, ?, ?, ?, ?, ?, ?)",
                       (f"wiki-{index}", name, title, "Results", intro, '["name", "score"]', 1))
    return ReadOnlySQLiteRunner(path)


def test_inspect_catalog_is_bounded_and_keyword_ranked(retrieval, catalog_runner, invoke):
    """只对少量已选实体表读结构，关键词覆盖标题、简介并按匹配词数排序。"""
    toolbox = MultiSourceToolbox(retrieval, catalog_runner, dataset="hybridqa")
    catalog_runner.inspect_schema = Mock(wraps=catalog_runner.inspect_schema)
    first = invoke(toolbox, "inspect_schema")
    assert len(first["tables"]) == 8
    assert [table["table_name"] for table in first["tables"]] == [f"tbl_{i:03d}" for i in range(8)]
    assert all(call.kwargs["table_names"] is not None for call in catalog_runner.inspect_schema.call_args_list)
    catalog_runner.inspect_schema.reset_mock()

    matched = invoke(toolbox, "inspect_schema", keyword="RETRIEVAL agent", limit=1, sample_rows=1)
    assert [table["table_name"] for table in matched["tables"]] == ["tbl_354"]
    assert matched["table_matches"][0]["title"] == "Retrieval leaderboard"
    assert matched["table_matches"][0]["lexical_score"] == 2
    assert matched["tables"][0]["sample_rows"] == [{"name": "example", "score": 354 / 355}]
    catalog_runner.inspect_schema.assert_called_once_with(table_names=["tbl_354"], sample_rows=1)
    two = invoke(toolbox, "inspect_schema", keyword="retrieval", limit=3)
    assert [table["table_name"] for table in two["tables"]] == ["tbl_200", "tbl_354"]
    assert invoke(toolbox, "inspect_schema", keyword="nonexistent")["tables"] == []
    explicit = invoke(toolbox, "inspect_schema", table_names=["tbl_123"], keyword="retrieval", limit=1)
    assert [table["table_name"] for table in explicit["tables"]] == ["tbl_123"]
    assert not toolbox.seen_sql_refs


def test_query_sql_results_citations_and_turn_reset(toolbox, invoke):
    """围栏清理、行数限制与顺序引用保持一致，新问题重新从 q1 编号。"""
    result = invoke(toolbox, "query_sql", sql="```sql\nSELECT * FROM papers ORDER BY paper_id\n```")
    assert result["ok"] and result["sql"] == "SELECT * FROM papers ORDER BY paper_id"
    assert result["columns"] == ["paper_id", "title"]
    assert result["rows"] == [{"paper_id": "p1", "title": "Retrieval"}]
    assert result["row_count"] == 1 and result["truncated"]
    assert result["sql_ref"] == "sql:q1" and result["citation"] == "[sql:q1]"
    assert result["error_type"] is None and result["error_message"] is None
    assert result["diagnostic_hint"] is None and result["schema_context"] == []
    assert result["latency_ms"] > 0 and toolbox.seen_sql_refs["sql:q1"] == result
    second = invoke(toolbox, "query_sql", sql="```\nWITH x AS (SELECT 2 AS n) SELECT n FROM x\n```")
    assert second["ok"] and second["sql_ref"] == "sql:q2" and second["rows"] == [{"n": 2}]
    invoke(toolbox, "grep_docs", pattern="lambda=0.5")
    assert toolbox.seen_chunk_ids
    toolbox.reset_turn()
    assert toolbox.seen_sql_refs == {} and toolbox.seen_chunk_ids == set()
    assert invoke(toolbox, "query_sql", sql="SELECT 1")["sql_ref"] == "sql:q1"


@pytest.mark.parametrize("sql", ["DROP TABLE papers", "INSERT INTO papers VALUES ('x', 'x')",
    "PRAGMA table_info(papers)", "EXPLAIN QUERY PLAN SELECT * FROM papers",
    "WITH x AS (SELECT 1) DELETE FROM papers", "SELECT 1; SELECT 2",
    "```SQL\nDROP TABLE papers\n```"])
def test_sql_safety_hook_never_calls_runner(toolbox, invoke, sql):
    """工具层 Hook 先于执行器拒绝危险语句，拒绝诊断同样可追踪。"""
    toolbox.sql_runner.query_sql = Mock(side_effect=AssertionError("禁止把危险 SQL 交给执行器"))
    result = invoke(toolbox, "query_sql", sql=sql)
    assert not result["ok"] and result["error_type"] == "forbidden_sql"
    assert result["error_message"] and result["diagnostic_hint"]
    assert result["rows"] == [] and result["schema_context"] == []
    assert result["sql_ref"] == "sql:q1" and toolbox.seen_sql_refs["sql:q1"] == result
    toolbox.sql_runner.query_sql.assert_not_called()


@pytest.mark.parametrize("sql", ["SELECT nonexistent FROM papers", "SELECT FROM papers"])
def test_sql_self_healing_diagnostics(toolbox, invoke, sql):
    """语法/列名错误返回涉及表结构和样例，模型下一次提交修复查询即可继续。"""
    error = invoke(toolbox, "query_sql", sql=sql)
    assert not error["ok"] and error["error_type"] == "sql_error"
    assert error["error_message"] and error["diagnostic_hint"]
    context = error["schema_context"][0]
    assert context["table_name"] == "papers" and context["sample_rows"]
    assert context["columns"][1]["name"] == "title"
    repaired = invoke(toolbox, "query_sql", sql="SELECT title FROM papers WHERE paper_id='p1'")
    assert repaired["ok"] and repaired["rows"] == [{"title": "Retrieval"}]
    assert repaired["sql_ref"] == "sql:q2" and len(toolbox.seen_sql_refs) == 2


def test_empty_sql_result_has_repair_hint(toolbox, invoke):
    """成功但为空也附筛选值样例，供模型调整条件。"""
    result = invoke(toolbox, "query_sql", sql="SELECT * FROM papers WHERE title='retrieval'")
    assert result["ok"] and result["row_count"] == 0 and result["rows"] == []
    assert result["error_type"] is None and result["diagnostic_hint"]
    assert result["schema_context"][0]["sample_rows"][0]["title"] == "Retrieval"


def test_document_only_database_tools_are_graceful(retrieval, invoke):
    """纯文档数据集既不公开 SQL 函数，也能对误调用返回清晰提示。"""
    toolbox = MultiSourceToolbox(retrieval, dataset="qasper")
    assert not toolbox.has_sql
    expected = {"ok": False, "error_type": "no_database",
                "diagnostic_hint": "当前数据集无 SQLite 结构化数据库，请改用文档检索工具。"}
    assert invoke(toolbox, "inspect_schema") == expected
    assert invoke(toolbox, "query_sql", sql="SELECT 1") == expected
    assert toolbox.seen_sql_refs == {}
    assert len(toolbox.openai_tool_schemas()) == 4


def test_function_schemas_match_dispatch_and_signatures(toolbox):
    """函数定义符合 OpenAI 外形，参数、默认值和必填项与实际 Python 方法一致。"""
    assert toolbox.has_sql and toolbox.dataset == "scholar_bench"
    schemas = toolbox.openai_tool_schemas()
    json.dumps(schemas, ensure_ascii=False)
    assert [schema["function"]["name"] for schema in schemas] == [
        "search_docs", "grep_docs", "list_paper_sections", "read_doc_window", "inspect_schema", "query_sql"]
    for schema in schemas:
        assert schema["type"] == "function"
        function = schema["function"]
        assert function["description"]
        parameters = function["parameters"]
        assert parameters["type"] == "object" and not parameters["additionalProperties"]
        signature = inspect.signature(getattr(toolbox, function["name"]))
        assert set(parameters["properties"]) == set(signature.parameters)
        required = [name for name, param in signature.parameters.items() if param.default is inspect.Parameter.empty]
        assert parameters["required"] == required
        for name, param in signature.parameters.items():
            prop = parameters["properties"][name]
            assert prop["type"]
            if param.default is not inspect.Parameter.empty:
                assert prop["default"] == param.default
    assert toolbox.openai_tool_schemas(doc_only=True) == schemas[:4]
    assert toolbox.dispatch("inspect_schema")["ok"]
    assert toolbox.dispatch("reset_turn")["error_type"] == "unknown_tool"
    assert toolbox.dispatch("__class__")["error_type"] == "unknown_tool"


@pytest.mark.parametrize("arguments", [
    {"query": "x", "result_id": "bad"}, {}, [], ["query"], "query", 1, False])
def test_dispatch_returns_structured_argument_errors(toolbox, arguments):
    """模型编造字段、漏必填参数或传入非对象时，只返回诊断，不中断批次。"""
    result = toolbox.dispatch("search_docs", arguments)
    assert result["ok"] is False and result["error_type"] == "invalid_arguments"
    assert result["error_message"] and "search_docs" in result["diagnostic_hint"]
    assert not toolbox.seen_chunk_ids and not toolbox.seen_sql_refs


def test_real_scholar_bench_sqlite_smoke(invoke):
    """共享真实库若已存在，只读验证五表结构及真实记录，不落盘或调用模型。"""
    path = Path("/home/wzh/scholar-harness-rag/data/processed/scholar_bench/scholar_bench.sqlite")
    if not path.exists():
        pytest.skip("本机没有共享 Scholar-Bench SQLite 数据库")
    toolbox = MultiSourceToolbox(None, ReadOnlySQLiteRunner(path), dataset="scholar_bench")
    schema = invoke(toolbox, "inspect_schema")
    assert schema["ok"] and {table["table_name"] for table in schema["tables"]} == {
        "papers", "models", "datasets", "metrics_results", "citations"}
    assert all(table["row_count"] > 0 for table in schema["tables"])
    result = invoke(toolbox, "query_sql", sql="SELECT COUNT(*) AS n FROM papers")
    assert result["ok"] and result["rows"][0]["n"] >= 30 and result["citation"] == "[sql:q1]"
