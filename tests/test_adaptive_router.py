"""Adaptive 路由与升级测试：全部使用 mock 模型、临时缓存和本地 SQLite。"""

from copy import deepcopy
import json
import sqlite3

import httpx
import pytest
from pydantic import ValidationError

from scholar_harness.db import ReadOnlySQLiteRunner
from scholar_harness.harness.router import ComplexityRouter, FastPathResult, RouteDecision
from scholar_harness.harness.state import AgentState
from scholar_harness.harness.trace import StepTrace
from scholar_harness.llm import LLMDiskCache, UnifiedLLMClient
from scholar_harness.tools import MultiSourceToolbox


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """意外发起网络调用立即失败，确保离线测试不会产生云费用。"""
    def fail(*args, **kwargs):
        raise AssertionError("路由单测禁止网络请求")
    monkeypatch.setattr(httpx.Client, "send", fail)
    monkeypatch.setattr(httpx.AsyncClient, "send", fail)


def model(tmp_path, answers):
    """每次调用用明确的 Token 数，便于核对成功及失败路径的记账。"""
    responses = [{"choices": [{"message": {"content": answer}}],
                  "usage": {"prompt_tokens": 30, "completion_tokens": 10}} for answer in answers]
    return UnifiedLLMClient(provider="mock", cache=LLMDiskCache(tmp_path / "cache.sqlite3"),
                            scripted_responses=responses)


@pytest.mark.parametrize("question,has_sql,history,route", [
    ("How many papers are available?", True, None, "fast_sql"),
    ("What is the maximum score?", True, None, "fast_sql"),
    ("List papers with score greater than 90", True, None, "fast_sql"),
    ("Papers with score >= 90", True, None, "fast_sql"),
    ("What is the accuracy of model X?", True, None, "fast_sql"),
    ("Which model has the highest score?", True, None, "fast_sql"),
    ("筛选得分大于 90 的论文，列出前五名", True, None, "fast_sql"),
    ("统计论文数量和平均分", True, None, "fast_sql"),
    ("What is retrieval augmented generation?", True, None, "fast_doc"),
    ("What is accuracy?", True, None, "fast_doc"),
    ("How does the architecture work in paper A?", True, None, "fast_doc"),
    ("How many layers are described in this section?", False, None, "fast_doc"),
    ("解释这篇论文的方法", False, None, "fast_doc"),
    ("Compare ReAct and Reflexion", True, None, "harness_loop"),
    ("Contrast these systems", False, None, "harness_loop"),
    ("What is the difference between A and B?", True, None, "harness_loop"),
    ("比较两篇论文的差异", True, None, "harness_loop"),
    ("Explain arXiv:2401.12345 and 2402.54321", True, None, "harness_loop"),
    ("Explain hep-th/9901001 and cs/9901002", False, None, "harness_loop"),
    ("Explain paper Alpha and paper Beta", True, None, "harness_loop"),
    ("Explain ReAct and Reflexion", True, None, "harness_loop"),
    ("介绍论文 ReAct 和 Reflexion", False, None, "harness_loop"),
    ("介绍《Attention Is All You Need》和《ReAct》", True, None, "harness_loop"),
    ("Find the top model and explain its method", True, None, "harness_loop"),
    ("统计最高分论文并总结其机制", True, None, "harness_loop"),
    ("How many samples and why were they selected?", False, None, "harness_loop"),
    ("How does it work?", True, [{"question": "论文 A"}], "harness_loop"),
    ("Only keep those after 2020", True, [{"question": "排名"}], "harness_loop"),
    ("What about their datasets?", False, [{"question": "方法"}], "harness_loop"),
    ("它们再按得分排序，只保留上述论文", True, [{"question": "论文"}], "harness_loop"),
    ("核对正文和表格是否一致", True, None, "harness_loop"),
    ("Does the evidence disagree or conflict?", False, None, "harness_loop"),
    ("Are the numbers consistent?", True, None, "harness_loop"),
    ("The results are inconsistent", True, None, "harness_loop"),
    # 边界：无历史的代词、重复论文版本、英文词内部子串不能触发复杂规则。
    ("How does it work?", False, [], "fast_doc"),
    ("Explain 2401.12345v1 and 2401.12345v2", False, None, "fast_doc"),
    ("Explain paper Alpha and paper Alpha", True, None, "fast_doc"),
    ("Define accountability and title", True, [{"question": "历史"}], "fast_doc"),
    ("Define the methodology", True, None, "fast_doc"),
])
def test_rule_classification(question, has_sql, history, route):
    decision = ComplexityRouter().classify(question, has_sql=has_sql, turn_history=history)
    assert decision.route == route
    assert decision.reason and decision.method == "rule"
    assert 0 <= decision.confidence <= 1 and decision.latency_ms >= 0
    assert not decision.escalated and decision.escalation_reason is None


@pytest.mark.parametrize("confidence", [-0.1, 1.1])
def test_confidence_contract(confidence):
    with pytest.raises(ValidationError):
        RouteDecision(route="fast_doc", reason="单跳检索", confidence=confidence)


def test_optional_llm_classifier(tmp_path):
    llm = model(tmp_path, [json.dumps({"route": "harness_loop", "reason": "需要进一步取证", "confidence": 0.8})])
    decision = ComplexityRouter(llm, use_llm_classifier=True).classify("Explain the experiment")
    assert decision.route == "harness_loop" and decision.method == "llm"
    assert decision.confidence == 0.8 and decision.reason == "需要进一步取证"
    assert decision.latency_ms >= 0


def test_complex_rules_precede_optional_llm(tmp_path):
    llm = model(tmp_path, [])
    decision = ComplexityRouter(llm, use_llm_classifier=True).classify("Compare A and B")
    assert decision.route == "harness_loop" and decision.method == "rule"
    assert ComplexityRouter(use_llm_classifier=True).classify("count papers").route == "fast_sql"


def test_llm_classifier_respects_document_only_dataset(tmp_path):
    llm = model(tmp_path, ['{"route":"fast_sql","reason":"直接统计","confidence":0.9}'])
    decision = ComplexityRouter(llm, use_llm_classifier=True).classify("How many layers?", has_sql=False)
    assert decision.route == "fast_doc" and decision.method == "llm"


class RecordingToolbox:
    """记录分发参数；快通道不允许隐式调用 grep、重试或清空账本。"""

    def __init__(self, result):
        self.result, self.calls = result, []

    def dispatch(self, name, arguments):
        self.calls.append((name, arguments))
        if name == "inspect_schema":
            return {"ok": True, "tables": [{"table_name": "papers", "columns": [{"name": "score"}]}]}
        return deepcopy(self.result)


def sql_result(**fields):
    return {"ok": True, "rows": [{"score": 95}], "sql_ref": "sql:q1", **fields}


def doc_result(score=0.9, low_confidence=False):
    return {"hits": [{"paper_id": "p1", "chunk_id": "p1#c1", "text": "使用分层记忆。",
                      "rerank_score": score, "citation": "[doc:p1#c1]"}],
            "low_confidence_signal": low_confidence,
            "filtered_out": [{"chunk_id": "p2#c1", "reason": "below_crag_low_threshold"}]}


def execute(tmp_path, route, result, answers):
    router = ComplexityRouter()
    state = AgentState(question="测试问题")
    box = RecordingToolbox(result)
    decision = RouteDecision(route=route, reason="测试指定快通道", confidence=0.9)
    output = router.execute_fast_path(state.question, box, model(tmp_path, answers), state, decision)
    # 每次成功/失败都能直接交给统一 Trace 模型和 JSONL 日志。
    assert output.decision is decision and output.cost_rmb == 0.0
    assert FastPathResult.model_validate_json(output.model_dump_json()) == output
    for index, step in enumerate(output.steps):
        assert StepTrace.model_validate(step).step_index == index and step["latency_ms"] >= 0
    return output, state, box


def test_fast_sql_success_and_accounting(tmp_path):
    output, state, box = execute(tmp_path, "fast_sql", sql_result(), ["SELECT MAX(score) FROM papers", "最高分为 95 [sql:q1]。"])
    assert output.succeeded and not output.decision.escalated
    assert output.answer == "最高分为 95 [sql:q1]。"
    assert box.calls == [("inspect_schema", {"keyword": "测试问题", "limit": 5}),
                         ("query_sql", {"sql": "SELECT MAX(score) FROM papers"})]
    assert state.query_history == ["SELECT MAX(score) FROM papers"]
    assert state.verified_facts[0].source_id == "sql:q1"
    assert [s["kind"] for s in output.steps] == ["tool", "llm", "tool", "llm"]
    assert (output.prompt_tokens, output.completion_tokens) == (60, 20)


@pytest.mark.parametrize("result", [sql_result(ok=False, rows=[], error_type="sql_error"), sql_result(rows=[])])
def test_fast_sql_error_or_empty_escalates_without_synthesis(tmp_path, result):
    output, state, box = execute(tmp_path, "fast_sql", result, ["SELECT missing FROM papers"])
    assert not output.succeeded and output.decision.escalated
    assert output.decision.escalation_reason == "fast_sql 查询报错或返回空结果，自动升级至 harness_loop"
    assert output.decision.route == "fast_sql" and len(box.calls) == 2
    assert state.query_history == ["SELECT missing FROM papers"] and not state.verified_facts
    assert {key: output.steps[2]["result_summary"][key] for key in result} == result
    assert (output.prompt_tokens, output.completion_tokens) == (30, 10)


@pytest.mark.parametrize("draft", ["", "   ", "UNANSWERABLE", "UNANSWERABLE：缺少实验条件"])
@pytest.mark.parametrize("route", ["fast_sql", "fast_doc"])
def test_empty_or_unanswerable_draft_preserves_evidence_for_escalation(tmp_path, draft, route):
    answers = ["SELECT score FROM papers", draft] if route == "fast_sql" else [draft]
    output, state, _ = execute(tmp_path, route, sql_result() if route == "fast_sql" else doc_result(), answers)
    assert not output.succeeded and output.decision.escalated
    assert "草稿为空或证据不足" in output.decision.escalation_reason
    assert "harness_loop" in output.decision.escalation_reason and state.verified_facts
    assert output.prompt_tokens == 30 * len(answers)


def test_fast_doc_success_and_trace(tmp_path):
    output, state, box = execute(tmp_path, "fast_doc", doc_result(score=0.45), ["方法使用分层记忆 [doc:p1#c1]。"])
    assert output.succeeded and not output.decision.escalated
    assert "[doc:p1#c1]" in output.answer
    assert box.calls == [("search_docs", {"query": "测试问题", "top_k": 5})]
    assert state.verified_facts[0].source_id == "doc:p1#c1" and state.query_history == ["测试问题"]
    assert output.steps[0]["rerank_scores"] == [0.45] and output.steps[0]["filtered_out"]
    assert (output.prompt_tokens, output.completion_tokens) == (30, 10)


@pytest.mark.parametrize("result", [doc_result(low_confidence=True), doc_result(score=0.449),
                                        doc_result(score=None), {"hits": []}])
def test_fast_doc_low_confidence_escalates_before_llm(tmp_path, result):
    output, state, box = execute(tmp_path, "fast_doc", result, [])
    assert not output.succeeded and output.decision.escalated
    assert output.decision.escalation_reason == "fast_doc 检索低置信或最高精排分低于阈值，自动升级至 harness_loop"
    assert len(box.calls) == len(output.steps) == 1
    assert output.prompt_tokens == output.completion_tokens == 0
    assert bool(state.verified_facts) == bool(result.get("hits"))


def test_custom_doc_threshold_and_harness_route(tmp_path):
    state = AgentState(question="正文方法")
    box, llm = RecordingToolbox(doc_result(score=0.6)), model(tmp_path, [])
    decision = RouteDecision(route="fast_doc", reason="正文", confidence=0.9)
    output = ComplexityRouter(fast_doc_min_score=0.7).execute_fast_path(state.question, box, llm, state, decision)
    assert output.decision.escalated and not output.succeeded
    box.calls.clear()
    decision = RouteDecision(route="harness_loop", reason="复杂问题", confidence=0.9)
    output = ComplexityRouter().execute_fast_path(state.question, box, llm, state, decision)
    assert not output.succeeded and not box.calls and not output.decision.escalated


def test_sql_synthesis_uses_existing_toolbox_reference(tmp_path):
    """升级链或复用工具箱已有查询时，模型与账本都沿用真实引用而非重置 q1。"""
    requests = []

    def handler(**request):
        requests.append(request)
        text = "SELECT score FROM papers" if len(requests) == 1 else "95 [sql:q7]"
        return {"choices": [{"message": {"content": text}}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 10}}

    llm = UnifiedLLMClient(provider="mock", mock_handler=handler,
                           cache=LLMDiskCache(tmp_path / "cache.sqlite3"))
    box, state = RecordingToolbox(sql_result(sql_ref="sql:q7")), AgentState(question="最高分")
    decision = ComplexityRouter().classify(state.question)
    output = ComplexityRouter().execute_fast_path(state.question, box, llm, state, decision)
    assert output.succeeded and state.verified_facts[0].source_id == "sql:q7"
    assert "SELECT" in requests[0]["messages"][0]["content"]
    assert "papers" in requests[0]["messages"][1]["content"]
    assert "[sql:q7]" in requests[1]["messages"][0]["content"]
    assert json.loads(requests[1]["messages"][1]["content"])["evidence"]["rows"] == [{"score": 95}]


@pytest.mark.parametrize("sql,answer,succeeded", [
    ("```sql\nWITH x AS (SELECT MAX(score) AS score FROM papers) SELECT score FROM x\n```", "95 [sql:q1]", True),
    ("SELECT missing FROM papers", "", False),
    ("SELECT score FROM papers WHERE score > 100", "", False),
    ("DELETE FROM papers", "", False),
])
def test_real_toolbox_readonly_sql_and_fallback(tmp_path, sql, answer, succeeded):
    """真实工具箱集成覆盖围栏、WITH、安全拒绝、执行错误与空行诊断。"""
    path = tmp_path / "papers.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE papers (score REAL)")
        db.execute("INSERT INTO papers VALUES (95)")
    box = MultiSourceToolbox(None, ReadOnlySQLiteRunner(path))
    llm = model(tmp_path, [sql, answer] if answer else [sql])
    state = AgentState(question="最高分")
    decision = ComplexityRouter().classify(state.question)
    output = ComplexityRouter().execute_fast_path(state.question, box, llm, state, decision)
    assert output.succeeded == succeeded and output.decision.escalated != succeeded
    assert output.cost_rmb == 0.0 and "sql:q1" in box.seen_sql_refs
    assert bool(state.verified_facts) == succeeded
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT score FROM papers").fetchall() == [(95.0,)]
