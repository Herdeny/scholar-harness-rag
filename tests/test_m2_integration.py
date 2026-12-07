"""M2 真实数据集成：只替换生成和模型打分，保留索引、SQL、工具、Harness 全链路。

本机有 Scholar-Bench 时读取真实库的临时副本；无数据机器跳过真实语料测试。
GPU 模型的真实调用与测量由 benchmark_m2_smoke 单独复现，单测不下载模型。
"""

import hashlib
import json
import re
import shutil
import subprocess
import sys
import threading

import httpx
import numpy as np
import pytest

from eval.checkpoint import load_predictions
from eval.m2_mock import m2_response, reply
from eval.metrics import summarize
from eval.run_eval import default_data_dir, main
from scholar_harness.baselines import B3FixedPipelineRAG, B4DynamicHarnessRAG
from scholar_harness.config import ScholarConfig
from scholar_harness.contracts import EvalQuestion
from scholar_harness.db import ReadOnlySQLiteRunner
from scholar_harness.harness import DynamicHarnessRunner
from scholar_harness.harness.state import AgentState
from scholar_harness.harness.trace import TraceLogger
from scholar_harness.llm import LLMDiskCache, UnifiedLLMClient
from scholar_harness.retrieval import CRAGRelevanceFilter, HybridRetrievalService
from scholar_harness.tools import MultiSourceToolbox


class OfflineEncoder:
    """稳定词哈希向量，不替换真实 FAISS、BM25 与 RRF 代码。"""

    cache_key = "m2-integration-word-hash-v1"

    def encode(self, texts):
        vectors = np.ones((len(texts), 32), dtype=np.float32)
        for vector, text in zip(vectors, texts):
            for word in re.findall(r"\w+", text.lower()):
                vector[int(hashlib.sha256(word.encode()).hexdigest()[:8], 16) % 32] += 1
        return vectors


class OfflineReranker:
    """词项重叠打分替身；不把离线测试分数解释成 BGE 实测。"""

    def score(self, query, texts):
        words = set(re.findall(r"\w+", query.lower()))
        return [0.3 + 0.6 * len(words & set(re.findall(r"\w+", text.lower()))) / max(1, len(words))
                for text in texts]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """集成测试只允许本地 mock 生成，意外 HTTP 请求直接报错。"""
    def fail(*args, **kwargs):
        raise AssertionError("M2 集成测试不得联网")
    monkeypatch.setattr(httpx.Client, "send", fail)
    monkeypatch.setattr(httpx.AsyncClient, "send", fail)


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    """复制真实数据库及完整两篇高覆盖论文，避免改写共享数据或 GPU 索引。"""
    source = default_data_dir() / "scholar_bench"
    if not (source / "scholar_bench.sqlite").exists():
        pytest.skip("本机尚无真实 Scholar-Bench 数据")
    directory = tmp_path_factory.mktemp("m2-data") / "scholar_bench"
    directory.mkdir()
    shutil.copy2(source / "scholar_bench.sqlite", directory / "scholar_bench.sqlite")
    runner = ReadOnlySQLiteRunner(directory / "scholar_bench.sqlite")
    rows = runner.query_sql("SELECT p.paper_id,p.title,COUNT(*) AS n FROM papers p "
        "JOIN metrics_results r USING(paper_id) GROUP BY p.paper_id ORDER BY n DESC,p.paper_id LIMIT 2").rows
    papers = [row["paper_id"] for row in rows]
    for name in ["chunks.jsonl", "flattened_chunks.jsonl"]:
        lines = [line for line in (source / name).read_text(encoding="utf-8").splitlines()
                 if json.loads(line)["paper_id"] in papers]
        (directory / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    questions = [EvalQuestion.model_validate_json(line) for line in
        (source / "dev_smoke_20.jsonl").read_text(encoding="utf-8").splitlines()]
    (directory / "dev_smoke_20.jsonl").write_text("\n".join(q.model_dump_json() for q in questions) + "\n")
    retrieval = HybridRetrievalService(OfflineEncoder(), OfflineReranker()).build_or_load(
        directory / "chunks.jsonl", directory / "index_chunks")
    return directory, retrieval, runner, questions, papers


def client_at(tmp_path, handler=m2_response):
    """每个测试单独缓存；足够高的本地 Token 上限覆盖真实长 Schema 返回。"""
    config = ScholarConfig()
    config.harness.max_question_tokens = 200000
    return UnifiedLLMClient("mock", config=config,
        cache=LLMDiskCache(tmp_path / "responses.sqlite3"), mock_handler=handler)


def test_real_cross_source_sql_repair_citations_and_b3_limit(bench, tmp_path):
    """问题来自开发集；真实错误列→真实 Schema→重写→目录→窗口→联合引用。"""
    directory, retrieval, runner, questions, papers = bench
    q = next(q for q in questions if q.answer_type == "cross_source" and q.gold_doc_ids == [papers[0]])
    llm = client_at(tmp_path)
    system = B4DynamicHarnessRAG(llm, MultiSourceToolbox(retrieval, runner), max_question_tokens=200000,
                               compression_threshold_tokens=1000000)
    assert isinstance(system, DynamicHarnessRunner)
    prediction, trace = system.run(q)
    tools = [s for s in trace.steps if s.tool_name and s.kind == "tool"]
    assert [s.tool_name for s in tools] == ["inspect_schema", "query_sql", "query_sql",
                                           "list_paper_sections", "read_doc_window"]
    assert tools[1].result_summary["error_type"] == "sql_error"
    context = tools[1].result_summary["schema_context"]
    assert any(c["name"] == "metric_value" for t in context for c in t["columns"])
    assert tools[2].sql_self_healed and tools[2].result_summary["ok"]
    assert "metric_score" in tools[2].sql_error["before"]["sql"]
    assert "metric_value" in tools[2].sql_error["after_sql"]
    assert "[sql:q2]" in prediction.answer and f"[doc:{q.gold_chunk_ids[0]}]" in prediction.answer
    assert prediction.retrieved_chunk_ids == q.gold_chunk_ids
    assert all(f.source_id.count("#") <= 1 for f in trace.verified_facts)
    assert summarize([q], [prediction])["exact_match"] == 1
    assert prediction.metadata["sql_error_count"] == prediction.metadata["sql_self_heal_count"] == 1
    assert prediction.metadata["sql_first_pass_ok"] is False and prediction.metadata["sql_exec_ok"] is True
    b3 = B3FixedPipelineRAG.from_data(directory, llm, encoder=OfflineEncoder(), reranker=OfflineReranker())
    fixed = b3.predict(q)
    assert len(fixed.metadata["stages"]) == 7 and fixed.sql is None
    assert not any(s.get("tool") == "query_sql" for s in fixed.metadata["trace"])
    assert summarize([q], [fixed])["exact_match"] == 0
    assert fixed.cost_rmb == prediction.cost_rmb == 0


def test_parallel_real_papers_compression_breaker_and_trace_roundtrip(bench, tmp_path):
    """在同一真实链路验证并发隔离、账本压缩、无进展熔断以及 JSONL/CLI。"""
    directory, _, runner, _, papers = bench
    # 强制初次检索全部低相关，验证子代理会改用真实目录和窗口取证。
    retrieval = HybridRetrievalService(OfflineEncoder(), OfflineReranker(),
        CRAGRelevanceFilter(high_threshold=0.99, low_threshold=0.99)).build_or_load(
            directory / "chunks.jsonl", directory / "index_chunks")
    barrier = threading.Barrier(2)
    threads, requests = set(), []
    explored, injected = False, False

    def handler(**request):
        nonlocal explored, injected
        messages = request["messages"]
        requests.append(json.loads(json.dumps(messages)))
        if messages[0]["content"].startswith("只读探索论文"):
            if not any(m["role"] == "tool" for m in messages):
                threads.add(threading.get_ident())
                barrier.wait(timeout=10)  # 串行实现会超时，证明两个子代理确实同时运行。
            return m2_response(**request)
        if any(m["role"] == "tool" and "papers" in json.loads(m["content"]) for m in messages):
            explored = True
        if explored and request.get("tools"):
            return reply(request, tool="grep_docs", arguments={"pattern": "NONEXISTENT_M2_EVIDENCE"})
        if explored:
            return reply(request, "证据不足，UNANSWERABLE")
        result = m2_response(**request)
        calls = result["choices"][0]["message"].get("tool_calls", [])
        if calls and calls[0]["function"]["name"] == "query_sql" and not injected:
            function = calls[0]["function"]
            arguments = json.loads(function["arguments"])
            arguments["sql"] = arguments["sql"].replace("COUNT(*)", "COUNT(r.metric_score)")
            function["arguments"] = json.dumps(arguments)
            injected = True
        return result

    llm = client_at(tmp_path, handler)
    state = AgentState(question="跨论文对比", pending_subgoals=["保留两篇论文的方法证据"])
    logger = TraceLogger(tmp_path / "traces.jsonl")
    box = MultiSourceToolbox(retrieval, runner)
    system = B4DynamicHarnessRAG(llm, box, state=state, trace_logger=logger,
        max_question_tokens=200000, compression_threshold_tokens=500, repeat_limit=3, max_workers=2)
    prediction, trace = system.run("Which two papers contribute the most metric cells? Then compare their methods using paper evidence.")
    assert len(threads) == 2
    exploration = next(s for s in trace.steps if s.tool_name == "explore_papers")
    assert {p["paper_id"] for p in exploration.subagent_traces} == set(papers)
    for subtrace in exploration.subagent_traces:
        paper = subtrace["paper_id"]
        assert subtrace["citations"] and all(c.startswith(f"doc:{paper}#") for c in subtrace["citations"])
        tools = [s for s in subtrace["steps"] if s["kind"] == "tool"]
        assert [s["tool_name"] for s in tools] == ["search_docs", "list_paper_sections", "read_doc_window"]
        assert tools[0]["result"]["low_confidence_signal"]
        assert all(s["arguments"].get("paper_ids", [s["arguments"].get("paper_id")]) == [paper] for s in tools)
        assert all(h["paper_id"] == paper for s in tools for h in s["result"].get("hits", []))
        assert all(h["paper_id"] == paper for s in tools for h in s["result"].get("chunks", []))
    assert trace.compression_events and all(e["saved_tokens"] > 0 for e in trace.compression_events)
    assert state.pending_subgoals == ["保留两篇论文的方法证据"]
    assert trace.sql_error_count == trace.sql_self_heal_count == 1
    assert any(f.source_id == "sql:q2" for f in state.verified_facts)
    assert all(any(f.source_id.startswith(f"doc:{paper}#") for f in state.verified_facts) for paper in papers)
    assert [s.result_summary["action"] for s in trace.steps if s.kind == "loop_breaker"] == ["nudge", "force_stop"]
    assert sum(s.kind == "tool" and s.tool_name == "grep_docs" and s.result_summary.get("error_type") != "step_limit"
               for s in trace.steps) == 3
    # 主模型只收到 findings/citations，不暴露子代理 steps 或全量原文。
    main_requests = [r for r in requests if not r[0]["content"].startswith("只读探索论文")]
    assert all("subagent_traces" not in json.dumps(r) for r in main_requests)
    assert any("Working Memory Ledger" in json.dumps(r) for r in main_requests)
    assert logger.load() == [trace] and prediction.metadata["turn_trace"] == trace.model_dump(mode="json")
    output = subprocess.run([sys.executable, "-m", "scholar_harness.harness.trace", str(logger.path)],
                            capture_output=True, text=True, check=True).stdout
    assert "子代理" in output and "压缩节省" in output and "loop_breaker" in output


@pytest.mark.parametrize("name", ["b3", "b4"])
def test_eval_cli_turn_trace_and_resume_real_data(bench, tmp_path, name):
    """B3/B4 统一 CLI 真正构建基线并续跑，轨迹能按 TurnTrace 无损加载。"""
    directory, _, _, _, _ = bench
    config = ScholarConfig()
    config.llm.cache_path = str(tmp_path / "cache.sqlite3")
    config.harness.max_question_tokens = 100000
    config_path = tmp_path / "config.yaml"
    config_path.write_text(config.model_dump_json())
    output = tmp_path / "run"
    args = ["--system", name, "--dataset", "scholar_bench", "--provider", "mock",
        "--data-dir", str(directory.parent), "--output-dir", str(output), "--config", str(config_path)]
    assert main([*args, "--limit", "1"], encoder=OfflineEncoder(), reranker=OfflineReranker())["n"] == 1
    summary = main([*args, "--limit", "2"], encoder=OfflineEncoder(), reranker=OfflineReranker())
    assert summary["n"] == 2 and summary["total_cost_rmb"] == 0
    traces = TraceLogger(output / "traces.jsonl").load()
    assert len(traces) == 2 and all(t.steps for t in traces)
    if name == "b4":
        assert all(t.route == "harness_loop" and t.tool_steps == 2 for t in traces)
    else:
        assert all(len([s for s in t.steps if s.stage]) == 7 for t in traces)
    before = (output / "traces.jsonl").read_bytes()
    # 破损的孤立尾部在续跑时按已提交预测里的完整 TurnTrace 重建。
    with (output / "traces.jsonl").open("a") as stream:
        stream.write('{"orphan":')
    main([*args, "--limit", "2"], encoder=OfflineEncoder(), reranker=OfflineReranker())
    assert (output / "traces.jsonl").read_bytes() == before
    assert len(load_predictions(output / "predictions.jsonl")) == 2


def test_b4_from_data_document_only_qasper(tmp_path):
    """纯文档数据无需 SQLite，问题仍直接进入动态循环。"""
    directory = tmp_path / "qasper"
    directory.mkdir()
    chunk = dict(chunk_id="p#c1", paper_id="p", title="Method", section_path="Method",
                 section_type="method", chunk_index=0, text="Retrieval uses a tree.")
    (directory / "chunks.jsonl").write_text(json.dumps(chunk) + "\n")
    system = B4DynamicHarnessRAG.from_data(directory, client_at(tmp_path),
        encoder=OfflineEncoder(), reranker=OfflineReranker())
    assert system.toolbox.sql_runner is None
    assert "query_sql" not in [s["function"]["name"] for s in system.toolbox.openai_tool_schemas()]
    question = EvalQuestion(qid="doc", dataset="qasper", split="dev", question="What is the retrieval method?",
                            gold_answers=["Retrieval uses a tree."], gold_chunk_ids=["p#c1"])
    prediction, trace = system.run(question)
    assert trace.route == "harness_loop" and prediction.retrieved_chunk_ids == ["p#c1"]
    assert prediction.answer == "Retrieval uses a tree. [doc:p#c1]"
