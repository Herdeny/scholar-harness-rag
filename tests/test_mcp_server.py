"""以标准 MCP 会话验证发现与调用；真实本地检索/SQLite 配合确定性模型，费用为零。"""

import inspect
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from unittest.mock import Mock

from fastmcp.client.transports import FastMCPTransport
from jsonschema import Draft202012Validator
from mcp import ClientSession
import numpy as np
import pytest

from scholar_harness.db import ReadOnlySQLiteRunner
from scholar_harness.mcp_server import server as module
from scholar_harness.retrieval import ChunkRecord, HybridRetrievalService
from scholar_harness.tools import MultiSourceToolbox

ROOT = Path(__file__).resolve().parents[1]
REAL_DATABASE = Path("/home/wzh/scholar-harness-rag/data/processed/scholar_bench/scholar_bench.sqlite")


class LocalEncoder:
    """小向量覆盖真实 FTS/FAISS/RRF 路径，不下载权重或使用 GPU。"""

    cache_key = "mcp-test-v1"

    def encode(self, texts):
        """按主题生成稳定向量，常数项保证非零。"""
        return np.array([[1.0, float("retrieval" in text.lower())] for text in texts], dtype=np.float32)


class LocalReranker:
    """词项命中为高相关，其余候选为低相关，稳定触发 CRAG。"""

    def score(self, query, texts):
        """给定查询与候选后返回确定性分数。"""
        return [0.9 if query.lower() in text.lower() else 0.01 for text in texts]


@pytest.fixture
def anyio_backend():
    """只使用已安装的 asyncio 后端，不额外要求 trio。"""
    return "asyncio"


@pytest.fixture
def corpus(tmp_path):
    """两篇论文及真实 SQLite 小库，覆盖章节邻块、公式与结构化数值。"""
    directory = tmp_path / "scholar_bench"
    directory.mkdir()
    rows = [("p1", "Introduction", "intro", "Overview of grounding."),
            ("p1", "Method", "method", "retrieval objective: L = L_ce + lambda * L_aux."),
            ("p1", "Method", "method", "retrieval uses lambda=0.5."),
            ("p1", "Results", "experiment", "Recall@5 reaches 0.8."),
            ("p2", "Recipe", "other", "Cook pasta with lambda=0.7 as a label.")]
    chunks = [ChunkRecord(chunk_id=f"{paper}#c{i}", paper_id=paper, title=f"Paper {paper}",
                          section_path=section, section_type=kind, chunk_index=i, text=text)
              for i, (paper, section, kind, text) in enumerate(rows)]
    (directory / "chunks.jsonl").write_text(
        "\n".join(chunk.model_dump_json() for chunk in chunks), encoding="utf-8")
    with sqlite3.connect(directory / "scholar_bench.sqlite") as db:
        db.execute("CREATE TABLE papers (paper_id TEXT PRIMARY KEY, title TEXT)")
        db.executemany("INSERT INTO papers VALUES (?, ?)", [("p1", "Retrieval"), ("p2", "Attention")])
    return directory


@pytest.fixture
def toolbox(corpus):
    """真实服务共享观测账本；仅模型编码与精排采用本地替身。"""
    retrieval = HybridRetrievalService(LocalEncoder(), LocalReranker()).build_or_load(
        corpus / "chunks.jsonl", corpus / "index_chunks")
    return MultiSourceToolbox(retrieval, ReadOnlySQLiteRunner(corpus / "scholar_bench.sqlite"),
                              dataset="scholar_bench")


@pytest.fixture
async def session(toolbox):
    """在内存双向消息流上连接真正的 SDK ClientSession，并完成 MCP 初始化握手。"""
    transport = FastMCPTransport(module.create_mcp_server(toolbox))
    async with transport.connect_session() as client:
        assert isinstance(client, ClientSession)
        initialized = await client.initialize()
        assert initialized.server_info.name == "scholar-harness-rag"
        yield client


async def call(session, name, **arguments):
    """发送标准 tools/call，检查协议成功及文本/结构化内容一致。"""
    result = await session.call_tool(name, arguments)
    assert not result.is_error
    payload = json.loads(result.content[0].text)
    assert payload == result.structured_content
    return payload


@pytest.mark.anyio
async def test_discovery_and_corpus_counts(session, toolbox):
    """发现七项工具并验证 JSON Schema、必填参数及默认值来自真实签名。"""
    tools = (await session.list_tools()).tools
    expected = {"search_docs", "grep_docs", "list_paper_sections", "read_doc_window",
                "inspect_schema", "query_sql", "corpus_info"}
    assert {tool.name for tool in tools} == expected
    for tool in tools:
        assert tool.description
        Draft202012Validator.check_schema(tool.input_schema)
        Draft202012Validator.check_schema(tool.output_schema)
        if tool.name == "corpus_info":
            assert not tool.input_schema.get("properties")
            continue
        parameters = inspect.signature(getattr(toolbox, tool.name)).parameters
        assert set(tool.input_schema["properties"]) == set(parameters)
        required = [name for name, value in parameters.items() if value.default is inspect.Parameter.empty]
        assert tool.input_schema.get("required", []) == required
        for name, value in parameters.items():
            if value.default is not inspect.Parameter.empty:
                assert tool.input_schema["properties"][name]["default"] == value.default
    assert await call(session, "corpus_info") == {
        "dataset": "scholar_bench", "has_sql": True, "seen_chunk_count": 0, "seen_sql_count": 0}
    await call(session, "grep_docs", pattern="lambda=0.5")
    await call(session, "query_sql", sql="SELECT 1")
    info = await call(session, "corpus_info")
    assert info["seen_chunk_count"] == info["seen_sql_count"] == 1
    toolbox.reset_turn()
    assert (await call(session, "corpus_info"))["seen_chunk_count"] == 0
    assert (await call(session, "corpus_info"))["seen_sql_count"] == 0


@pytest.mark.anyio
async def test_search_crag_citations_and_filters(session):
    """协议返回保留 CRAG 过滤审计、引用、范围参数与全部低相关的改写信号。"""
    result = await call(session, "search_docs", query="retrieval")
    assert [hit["chunk_id"] for hit in result["hits"]] == ["p1#c1", "p1#c2"]
    assert len(result["filtered_out"]) == 3
    assert all(hit["reason"] == "below_crag_low_threshold" for hit in result["filtered_out"])
    assert all(hit["citation"] == f"[doc:{hit['chunk_id']}]" for hit in result["hits"])
    assert not result["low_confidence_signal"]
    filtered = await call(session, "search_docs", query="retrieval", paper_ids=["p1"],
                          section_types=["method"], top_k=1)
    assert len(filtered["hits"]) == 1 and not filtered["filtered_out"]
    missing = await call(session, "search_docs", query="absent-topic")
    assert not missing["hits"] and len(missing["filtered_out"]) == 5
    assert missing["low_confidence_signal"] and missing["rewrite_hint"]


@pytest.mark.anyio
async def test_grep_and_progressive_reading(session):
    """公式按字面检索，正则保留符号语义，目录和窗口按需披露有限原文。"""
    exact = await call(session, "grep_docs", pattern="L = L_ce + lambda * L_aux.")
    assert exact["hits"][0]["citation"] == "[doc:p1#c1]"
    regex = await call(session, "grep_docs", pattern=r"lambda=0\.[57]", is_regex=True)
    assert [hit["chunk_id"] for hit in regex["hits"]] == ["p1#c2", "p2#c4"]
    limited = await call(session, "grep_docs", pattern="lambda", paper_ids=["p1"], max_hits=1)
    assert len(limited["hits"]) == 1 and limited["hits"][0]["paper_id"] == "p1"
    sections = (await call(session, "list_paper_sections", paper_id="p1"))["sections"]
    assert [section["section_path"] for section in sections] == ["Introduction", "Method", "Results"]
    assert sections[1]["chunk_count"] == 2 and sections[1]["first_chunk_id"] == "p1#c1"
    assert all("text" not in section for section in sections)
    window = await call(session, "read_doc_window", paper_id="p1", chunk_id="p1#c2", before=1, after=1)
    assert [chunk["chunk_id"] for chunk in window["chunks"]] == ["p1#c1", "p1#c2", "p1#c3"]
    assert all(chunk["citation"] == f"[doc:{chunk['chunk_id']}]" for chunk in window["chunks"])
    edge = await call(session, "read_doc_window", paper_id="p1", chunk_id="p1#c3", before=0, after=2)
    assert len(edge["chunks"]) == 1


@pytest.mark.anyio
async def test_sql_safety_and_self_healing(session):
    """只读安全拒绝仍是正常协议响应；列名错误附结构，随后可提交修复查询。"""
    schema = await call(session, "inspect_schema", table_names=["papers"], keyword="papers",
                        limit=1, sample_rows=1)
    assert schema["ok"] and len(schema["tables"]) == 1
    assert schema["tables"][0]["row_count"] == 2
    assert len(schema["tables"][0]["sample_rows"]) == 1
    selected = await call(session, "query_sql", sql="SELECT COUNT(*) AS n FROM papers")
    assert selected["ok"] and selected["rows"] == [{"n": 2}] and selected["citation"] == "[sql:q1]"
    blocked = await call(session, "query_sql", sql="DROP TABLE papers")
    assert not blocked["ok"] and blocked["error_type"] == "forbidden_sql"
    error = await call(session, "query_sql", sql="SELECT missing_column FROM papers")
    assert not error["ok"] and error["error_type"] == "sql_error"
    assert error["diagnostic_hint"] and error["schema_context"][0]["table_name"] == "papers"
    assert [column["name"] for column in error["schema_context"][0]["columns"]] == ["paper_id", "title"]
    repaired = await call(session, "query_sql", sql="SELECT title FROM papers WHERE paper_id='p1'")
    assert repaired["ok"] and repaired["rows"] == [{"title": "Retrieval"}]
    assert repaired["sql_ref"] == "sql:q4"
    empty = await call(session, "query_sql", sql="SELECT * FROM papers WHERE paper_id='missing'")
    assert empty["ok"] and not empty["rows"] and empty["schema_context"] and empty["diagnostic_hint"]


@pytest.mark.anyio
async def test_document_only_tools(toolbox):
    """没有数据库时仍可发现所有工具，SQL 调用给出明确诊断。"""
    toolbox.sql_runner = None
    async with FastMCPTransport(module.create_mcp_server(toolbox)).connect_session() as client:
        await client.initialize()
        assert len((await client.list_tools()).tools) == 7
        assert not (await call(client, "corpus_info"))["has_sql"]
        for name, arguments in [("inspect_schema", {}), ("query_sql", {"sql": "SELECT 1"})]:
            assert (await call(client, name, **arguments))["error_type"] == "no_database"


@pytest.mark.anyio
@pytest.mark.skipif(not REAL_DATABASE.exists(), reason="本机没有共享 Scholar-Bench SQLite 数据库")
async def test_materialized_scholar_bench():
    """真实四十篇论文通过标准 MCP tools/call 只读计数，不加载文档模型。"""
    toolbox = MultiSourceToolbox(None, ReadOnlySQLiteRunner(REAL_DATABASE), dataset="scholar_bench")
    async with FastMCPTransport(module.create_mcp_server(toolbox)).connect_session() as client:
        await client.initialize()
        result = await call(client, "query_sql", sql="SELECT COUNT(*) AS n FROM papers")
        assert result["ok"] and result["rows"] == [{"n": 40}]


@pytest.mark.parametrize("direct_directory", [False, True])
@pytest.mark.parametrize("with_sql", [False, True])
def test_build_toolbox(corpus, monkeypatch, direct_directory, with_sql):
    """真实加载 chunks/index_chunks 与可选 SQLite，并确认配置及设备传递。"""
    import scholar_harness.retrieval as retrieval

    encoder = Mock(return_value=LocalEncoder())
    reranker = Mock(return_value=LocalReranker())
    monkeypatch.setattr(retrieval, "BGEM3Encoder", encoder)
    monkeypatch.setattr(retrieval, "BGEReranker", reranker)
    if not with_sql:
        (corpus / "scholar_bench.sqlite").unlink()
    config = corpus / "config.yaml"
    config.write_text("retrieval:\n  crag_low_threshold: 0.3\nharness:\n  sql_max_rows: 1\n", encoding="utf-8")
    toolbox = module.build_toolbox(data_dir=corpus if direct_directory else corpus.parent,
                                   config_path=config, retrieval_device="cpu")
    assert toolbox.dataset == "scholar_bench" and toolbox.has_sql == with_sql
    assert toolbox.retrieval.crag_filter.low_threshold == 0.3
    assert (corpus / "index_chunks" / "index_meta.json").exists()
    encoder.assert_called_once_with("BAAI/bge-m3", device="cpu")
    reranker.assert_called_once_with("BAAI/bge-reranker-v2-m3", device="cpu")
    assert len(toolbox.search_docs("retrieval")["hits"]) == 2
    if with_sql:
        assert toolbox.sql_runner.max_rows == 1 and toolbox.sql_runner.uri.endswith("?mode=ro")


def test_default_fallback_does_not_load_shared_models(tmp_path, monkeypatch):
    """默认本地目录缺失时选择共享语料；截获建索引动作，不写共享索引或下载模型。"""
    monkeypatch.chdir(tmp_path)
    build = Mock(return_value=None)
    monkeypatch.setattr(HybridRetrievalService, "build_or_load", build)
    toolbox = module.build_toolbox(config_path=ROOT / "configs/default.yaml", retrieval_device="cpu")
    shared = REAL_DATABASE.parent
    build.assert_called_once_with(shared / "chunks.jsonl", shared / "index_chunks")
    assert toolbox.has_sql == REAL_DATABASE.exists()


@pytest.mark.parametrize("transport", ["stdio", "sse", "streamable-http"])
def test_cli_transport_options(monkeypatch, transport):
    """CLI 只对网络传输传入监听地址，模型构建参数和显式路径不丢失。"""
    build = Mock(return_value=object())
    server = Mock()
    monkeypatch.setattr(module, "build_toolbox", build)
    monkeypatch.setattr(module, "create_mcp_server", Mock(return_value=server))
    module.main(["--dataset", "qasper", "--data-dir", "/tmp/corpus", "--config", "/tmp/config.yaml",
                 "--retrieval-device", "cpu", "--transport", transport, "--host", "127.0.0.1", "--port", "8766"])
    build.assert_called_once_with("qasper", Path("/tmp/corpus"), config_path=Path("/tmp/config.yaml"),
                                  retrieval_device="cpu")
    options = {} if transport == "stdio" else {"host": "127.0.0.1", "port": 8766}
    server.run.assert_called_once_with(transport=transport, show_banner=False, **options)


def test_import_and_help_are_model_free():
    """新进程导入模块及查看帮助都不导入检索、Torch 或模型库。"""
    code = ("import sys; import scholar_harness.mcp_server.server; "
            "assert not {'torch', 'sentence_transformers', 'scholar_harness.retrieval'} & sys.modules.keys()")
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    result = subprocess.run([sys.executable, "-m", "scholar_harness.mcp_server.server", "--help"],
                            check=True, capture_output=True, text=True)
    assert "streamable-http" in result.stdout and "--retrieval-device" in result.stdout
    assert "RuntimeWarning" not in result.stderr
