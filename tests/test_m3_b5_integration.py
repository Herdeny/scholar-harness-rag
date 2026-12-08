"""M3 全链路离线集成：真实 SQLite/FTS5/FAISS，生成与模型打分使用明确替身。"""

import json
import sqlite3

import httpx
import pytest
from test_m2_integration import OfflineEncoder, OfflineReranker
from test_m3_boundary_sets import corpus  # noqa: F401

from data.scripts.build_m3_boundary_sets import build
from eval.checkpoint import load_predictions
from eval.m2_mock import reply
from eval.m3_mock import m3_response
from eval.metrics import (
    conflict_detection_f1,
    memory_compression_consistency,
    route_distribution,
    summarize,
    token_reduction_pct,
)
from eval.run_eval import main, parse_args, run_evaluation
from scholar_harness.baselines import B5FullScholarHarness
from scholar_harness.config import ScholarConfig
from scholar_harness.contracts import EvalPrediction, EvalQuestion
from scholar_harness.db import ReadOnlySQLiteRunner
from scholar_harness.harness import ComplexityRouter, TraceLogger, TurnTrace
from scholar_harness.llm import LLMDiskCache, UnifiedLLMClient
from scholar_harness.retrieval import HybridRetrievalService
from scholar_harness.tools import MultiSourceToolbox


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """即使环境提供云凭据，测试也不允许任何 HTTP 请求。"""
    def fail(*args, **kwargs):
        raise AssertionError("M3 集成测试禁止网络与付费 API")
    monkeypatch.setattr(httpx.Client, "send", fail)
    monkeypatch.setattr(httpx.AsyncClient, "send", fail)


def client_at(path, handler=m3_response, scripted=None):
    """每次测试缓存独立，使用高本地预算覆盖完整工具消息及压缩对照。"""
    return UnifiedLLMClient("mock", cache=LLMDiskCache(path / "responses.sqlite3"),
                            mock_handler=handler, scripted_responses=scripted)


@pytest.fixture
def small_box(tmp_path):
    """SQL 与文档描述同一模型，索引构建和只读 SQL 都走生产实现。"""
    db = tmp_path / "small.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE papers(title TEXT, score REAL)")
        conn.execute("INSERT INTO papers VALUES ('Atlas',78.5)")
    path = tmp_path / "chunks.jsonl"
    path.write_text(json.dumps({"chunk_id": "atlas#c1", "paper_id": "atlas", "title": "Atlas",
        "text": "Atlas achieves 78.5% accuracy on MMLU.", "section_path": "Method", "section_type": "method"}) + "\n")
    retrieval = HybridRetrievalService(OfflineEncoder(), OfflineReranker()).build_or_load(path, tmp_path / "index")
    return MultiSourceToolbox(retrieval, ReadOnlySQLiteRunner(db))


def scripted_client(tmp_path, answers):
    """文本与原生工具调用均由真实客户端解析和计量。"""
    def handler(**request):
        item = answers.pop(0)
        return reply(request, item) if isinstance(item, str) else reply(request, tool=item[0], arguments=item[1])
    return client_at(tmp_path, handler)


def test_fast_sql_hit_and_error_escalation_with_self_heal(small_box, tmp_path):
    """快通道只执行一次 SQL；失败诊断接入慢循环，修复沿用 sql:q2。"""
    system = B5FullScholarHarness(scripted_client(tmp_path / "hit", [
        "SELECT title,score FROM papers", "Atlas score 78.5 [sql:q1]."]), small_box)
    hit = system.predict("What is the highest score?")
    assert hit.metadata["route"] == "fast_sql" and not hit.metadata["escalated"]
    assert len([s for s in hit.metadata["trace"] if s["tool_name"] == "query_sql"]) == 1
    assert hit.metadata["citation_precision"] == 1 and hit.baseline == "b5"
    logger = TraceLogger(tmp_path / "traces.jsonl")
    system = B5FullScholarHarness(scripted_client(tmp_path / "heal", [
        "SELECT missing FROM papers", ("query_sql", {"sql": "SELECT title,score FROM papers"}),
        "Atlas score 78.5 [sql:q2]."]), small_box, trace_logger=logger, max_question_tokens=100000)
    healed, trace = system.run("What is the highest score?")
    assert healed.metadata["escalated"] and healed.metadata["final_route"] == "harness_loop"
    assert trace.route == "fast_sql" and trace.sql_error_count == trace.sql_self_heal_count == 1
    assert healed.metadata["sql_exec_ok"] and not healed.metadata["sql_first_pass_ok"]
    assert "[sql:q2]" in healed.answer and logger.load() == [trace]
    assert trace.steps[0].stage == "fast_sql"
    assert hit.prompt_tokens < healed.prompt_tokens
    assert all(p.cost_rmb == 0 for p in [hit, healed])


def test_fast_doc_hit_and_crag_escalation(small_box, tmp_path):
    """高相关直接回答；低相关改用精确 grep，保留初次被过滤片段。"""
    system = B5FullScholarHarness(scripted_client(tmp_path / "hit", [
        "Atlas achieves 78.5% accuracy on MMLU [doc:atlas#c1]."]), small_box)
    hit = system.predict("Explain Atlas method")
    assert hit.metadata["route"] == "fast_doc" and not hit.metadata["escalated"]
    small_box.retrieval.crag_filter.low_threshold = 0.99
    small_box.retrieval.crag_filter.high_threshold = 0.99
    system = B5FullScholarHarness(scripted_client(tmp_path / "miss", [
        ("grep_docs", {"pattern": "Atlas"}), "Atlas achieves 78.5% accuracy on MMLU [doc:atlas#c1]."]),
        small_box, max_question_tokens=100000)
    missed = system.predict("Explain Atlas method")
    assert missed.metadata["escalated"] and missed.metadata["sentence_faithfulness"] == 1
    assert missed.metadata["trace"][0]["filtered_out"]
    assert route_distribution([hit, missed])["escalation_rate"] == 0.5


def test_fabricated_citation_and_verifier_ablation(small_box, tmp_path):
    """伪引用删掉但仍计入草稿审计分母；关闭核验保留原始草稿。"""
    answer = "Atlas achieves 78.5% accuracy on MMLU [doc:atlas#c1] [doc:fake#c9]."
    for enabled in [True, False]:
        system = B5FullScholarHarness(scripted_client(tmp_path / str(enabled), [answer]), small_box,
                                      enable_verifier=enabled)
        pred = system.predict("Explain Atlas method")
        assert ("fake" not in pred.answer) == enabled
        assert pred.metadata["citation_precision"] == (0.5 if enabled else None)
        assert bool(pred.metadata["verification"]) == enabled


@pytest.mark.parametrize("toggle", ["router", "subagent", "compression", "crag"])
def test_ablation_switches_control_execution(small_box, tmp_path, toggle):
    """开关作用于实际工具列表、压缩路径与 CRAG 参数，不只写元数据。"""
    requests = []
    def handler(**request):
        requests.append(request)
        if request.get("tools") and not any(m["role"] == "tool" for m in request["messages"]):
            return reply(request, tool="grep_docs", arguments={"pattern": "Atlas"})
        return reply(request, "Atlas achieves 78.5% accuracy on MMLU [doc:atlas#c1].")
    system = B5FullScholarHarness(client_at(tmp_path, handler), small_box,
        **{f"enable_{toggle}": False}, max_question_tokens=100000)
    pred = system.predict("Compare the Atlas methods")
    assert pred.metadata["route"] == "harness_loop"
    if toggle == "router":
        system.router.classify = lambda *a, **k: pytest.fail("消融后不得调用分类器")
        assert system.predict("Atlas accuracy").metadata["route"] == "harness_loop"
    if toggle == "subagent":
        assert all("explore_papers" not in [t["function"]["name"] for t in r.get("tools", [])] for r in requests)
    if toggle == "crag":
        assert small_box.enable_crag is False
    if toggle == "compression":
        assert pred.metadata["compression_events"] == []


@pytest.fixture
def boundary_data(corpus, tmp_path):  # noqa: F811
    """完整生成 32×4、30、40 边界样本；长正文保证压缩对照确实触发。"""
    chunks = [json.loads(line) for line in (corpus / "chunks.jsonl").read_text().splitlines()]
    for chunk in chunks:
        if chunk["section_type"] == "method":
            chunk["text"] += " Evidence ledgers retain the initial paper and model across follow-up questions." * 40
    (corpus / "chunks.jsonl").write_text("".join(json.dumps(c) + "\n" for c in chunks))
    build(corpus, corpus, seed=42)
    return corpus


def read_questions(path):
    """读入统一评测契约；标签不会传入离线响应器。"""
    return [EvalQuestion.model_validate_json(line) for line in path.read_text().splitlines()]


def boundary_system(path, tmp_path, **options):
    """真实小库与可复现轻量检索，避免单测加载数 GB 权重。"""
    return B5FullScholarHarness.from_data(path, client_at(tmp_path), dataset="scholar_bench",
        encoder=OfflineEncoder(), reranker=OfflineReranker(), max_question_tokens=500000,
        compression_threshold_tokens=500, **options)


def test_complete_conflict_and_abstention_boundaries(boundary_data, tmp_path):
    """20 个正冲突及 10 个同分对照；30 个不可回答与 10 个真实 SQL 对照。"""
    system = boundary_system(boundary_data, tmp_path)
    conflicts = read_questions(boundary_data / "boundary/conflict_30.jsonl")
    predictions = [system.predict(q) for q in conflicts]
    score = conflict_detection_f1(conflicts, predictions)
    assert score["conflict_n"] == 30 and score["conflict_detection_f1"] == 1
    assert all("冲突" in p.answer and "controlled:" in p.answer
               for q, p in zip(conflicts, predictions) if q.metadata["synthetic"])
    questions = read_questions(boundary_data / "boundary/unanswerable_40.jsonl")
    predictions = [system.predict(q) for q in questions]
    score = summarize(questions, predictions)
    assert score["n"] == 40 and score["abstention_f1"] == score["abstention_accuracy"] == 1


def test_multi_turn_32_compression_consistency_and_resume(boundary_data, tmp_path):
    """128 轮分别运行开关压缩，检查实际事件、指代保留、引用唯一与断点续跑。"""
    questions = read_questions(boundary_data / "boundary/multi_turn_32.jsonl")
    results = {}
    for enabled in [False, True]:
        system = boundary_system(boundary_data, tmp_path / str(enabled), enable_compression=enabled)
        results[enabled] = [p for index in range(0, len(questions), 4)
                            for p in system.run_session(questions[index:index + 4])]
    score = memory_compression_consistency(results[False], results[True])
    assert score["memory_compression_n"] == 128 and score["memory_compression_consistency"] == 1
    assert sum(len(p.metadata["compression_events"]) for p in results[True]) > 0
    assert not any(p.metadata["compression_events"] for p in results[False])
    totals = {k: sum(p.prompt_tokens + p.completion_tokens for p in v) for k, v in results.items()}
    assert token_reduction_pct(totals[False], totals[True]) > 0
    # 后续 SQL 有轮次命名空间，且会话状态不会泄漏到下一组首轮。
    assert all(p.metadata["turn_trace"]["turn_index"] == index % 4 for index, p in enumerate(results[True]))
    assert any("sql:t2_" in p.answer for p in results[True])
    assert all(not p.is_unanswerable for p in results[True])
    output = tmp_path / "resume"
    system = boundary_system(boundary_data, tmp_path / "first")
    run_evaluation(questions[:2], system, output, manifest={"system": "b5"})
    restarted = boundary_system(boundary_data, tmp_path / "restart")
    run_evaluation(questions[:4], restarted, output, manifest={"system": "b5"})
    resumed = load_predictions(output / "predictions.jsonl")
    assert [p.answer for p in resumed] == [p.answer for p in results[True][:4]]
    assert len(resumed[-1].metadata["agent_state"]["turn_history"]) == 4
    assert TurnTrace.model_validate(resumed[-1].metadata["turn_trace"])


def test_cli_boundary_and_metric_denominators(boundary_data, tmp_path):
    """CLI 原生支持边界路径、消融与续跑；无核验样本返回不适用。"""
    args = parse_args(["--system", "b5", "--dataset", "scholar_bench_conflict", "--ablation", "router", "--no-verifier"])
    assert args.ablation == ["router"] and args.no_verifier
    config = ScholarConfig()
    config.harness.max_question_tokens = 500000
    config.llm.cache_path = str(tmp_path / "cache.sqlite3")
    path = tmp_path / "config.yaml"
    path.write_text(config.model_dump_json())
    # main 接受父数据目录；测试夹具名称改由目录映射提供。
    boundary_data.rename(boundary_data.parent / "scholar_bench")
    summary = main(["--system", "b5", "--dataset", "scholar_bench_conflict", "--data-dir", str(boundary_data.parent),
        "--output-dir", str(tmp_path / "cli"), "--config", str(path), "--limit", "2", "--no-verifier"],
        encoder=OfflineEncoder(), reranker=OfflineReranker())
    assert summary["n"] == 2 and summary["citation_precision"] is None and summary["conflict_n"] == 0
    left = [EvalPrediction(qid="a", answer="red blue"), EvalPrediction(qid="b", answer="yes")]
    right = [EvalPrediction(qid="a", answer="red green")]
    scores = memory_compression_consistency(left, right)
    assert scores["memory_compression_coverage"] == 0.5 and scores["memory_compression_f1_retention"] == 0.25
    assert token_reduction_pct(0, 3) is None and token_reduction_pct(100, 120) == -20
    assert ComplexityRouter().classify("count papers").route == "fast_sql"


def test_fast_path_respects_question_token_budget(small_box, tmp_path):
    """快通道与升级循环共用单题 Token 额度，不能在快通道绕过已有上限。"""
    def fail(**request):
        pytest.fail("无剩余 Token 时不允许调用生成器")
    system = B5FullScholarHarness(client_at(tmp_path, fail), small_box, max_question_tokens=1)
    prediction = system.predict("How many papers?")
    assert prediction.is_unanswerable and prediction.prompt_tokens == prediction.completion_tokens == 0
    assert prediction.metadata["escalated"]


def test_cost_plan_counts_turns_and_uses_configured_token_pricing():
    """32 会话必须计为 128 轮；改费率后表格通过同一个 TokenPricing 重算。"""
    from eval.benchmark_m3_preflight import cost_plan
    config = ScholarConfig(pricing={"deepseek-chat": {"input_cache_hit": 0,
        "input_cache_miss": 0, "output": 1}})
    plan = cost_plan(config)
    pilot, full = plan["scenarios"]
    assert pilot["predictions"] == 560 and full["predictions"] == 6600
    assert pilot["costs_rmb"]["0"] == pytest.approx(0.3214)
    assert full["costs_rmb"]["0.8"] == pytest.approx(4.1496)
    assert plan["local_vllm_rmb"] == 0


def test_b5_subagent_enabled_and_sequential_ablation(boundary_data, tmp_path):
    """完整 B5 真正派发两个只读子代理；关闭后使用主循环逐篇检索。"""
    question = "Which two papers contribute the most metric cells? Then compare their methods using paper evidence."
    for enabled in [True, False]:
        system = boundary_system(boundary_data, tmp_path / str(enabled), enable_subagent=enabled)
        pred = system.predict(question)
        substeps = [s for s in pred.metadata["trace"] if s["kind"] == "subagent"]
        assert bool(substeps) == enabled
        if enabled:
            assert len(substeps[0]["subagent_traces"]) == 2
            assert all(t["citations"] for t in substeps[0]["subagent_traces"])
        else:
            assert sum(s["tool_name"] == "search_docs" for s in pred.metadata["trace"]) >= 2
        assert not pred.is_unanswerable and pred.metadata["verification"]
