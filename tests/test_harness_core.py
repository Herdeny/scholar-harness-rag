"""Harness 离线契约测试：脚本模型、内存工具箱、零网络与零人民币费用。"""

from copy import deepcopy
import json
import subprocess
import sys
import threading
from types import SimpleNamespace

import httpx
import pytest

from scholar_harness.contracts import EvalQuestion
from scholar_harness.harness import DynamicHarnessRunner, ReadOnlySubagentRunner
from scholar_harness.harness.hooks import LoopBreaker, pre_tool_hook
from scholar_harness.harness.state import AgentState, VerifiedFact, compress_messages, estimate_messages_tokens
from scholar_harness.harness.trace import StepTrace, TraceLogger, TurnTrace
from scholar_harness.llm import LLMDiskCache, UnifiedLLMClient
from scholar_harness.tools import MultiSourceToolbox


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """任何意外云端请求立即失败；测试使用独立临时磁盘缓存。"""
    def fail(*args, **kwargs):
        raise AssertionError("离线测试不得访问网络")
    monkeypatch.setattr(httpx.Client, "send", fail)
    monkeypatch.setattr(httpx.AsyncClient, "send", fail)


def response(text="", calls=None):
    return {"choices": [{"message": {"content": text, "tool_calls": calls or []}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20}}


def call(name, arguments, call_id="call_1"):
    return {"id": call_id, "type": "function", "function": {
        "name": name, "arguments": json.dumps(arguments)}}


def client(tmp_path, scripts=None, handler=None):
    return UnifiedLLMClient(provider="mock", cache=LLMDiskCache(tmp_path / "cache.sqlite3"),
                            scripted_responses=scripts, mock_handler=handler)


class FakeToolbox:
    """仅记录分派，证据 ID 与真实工具箱一致；可注入 SQL 错误和长文档。"""
    has_sql = True

    def __init__(self, handler=None):
        self.calls, self.reset_count = [], 0
        self.handler = handler

    def reset_turn(self, **kwargs):
        self.reset_count += 1

    def openai_tool_schemas(self, doc_only=False):
        names = ["search_docs", "grep_docs", "list_paper_sections", "read_doc_window"]
        if not doc_only:
            names += ["query_sql", "inspect_schema"]
        return [{"type": "function", "function": {"name": name, "parameters": {
            "type": "object", "properties": {"query": {"type": "string"}}}}} for name in names]

    def dispatch(self, name, arguments):
        self.calls.append((name, deepcopy(arguments)))
        if self.handler:
            return self.handler(name, arguments)
        if name == "query_sql":
            return {"ok": True, "rows": [{"paper_id": "p1", "score": 95}], "source_id": "sql:q1"}
        return {"hits": [{"paper_id": "p1", "chunk_id": "c1", "text": "方法使用分层记忆。",
                           "rerank_score": 0.9}],
                "filtered_out": [{"paper_id": "p2", "chunk_id": "c9", "rerank_score": 0.01}]}


@pytest.mark.parametrize("extra,chunk_id,expected", [
    ({"source_id": "doc:explicit", "citation": "[doc:other]"}, "p1#c1", "doc:explicit"),
    ({"citation": "[doc:p1#c1]"}, "p1#c1", "doc:p1#c1"),
    ({}, "p1#c1", "doc:p1#c1"), ({}, "c1", "doc:p1#c1"),
])
def test_document_source_ids_preserve_real_toolbox_citations(extra, chunk_id, expected):
    """来源优先级兼容显式 ID、真实工具引用以及局部块号，不重复论文前缀。"""
    state = AgentState(question="来源对齐")
    state.observe("search_docs", {"query": "方法"}, {"hits": [
        {"paper_id": "p1", "chunk_id": chunk_id, "text": "方法", **extra}]})
    assert state.verified_facts[0].source_id == expected


@pytest.mark.parametrize("subagent", [False, True])
@pytest.mark.parametrize("raw_arguments", [
    '{"query": "x", "result_id": "bad"}', '{"query":', "[]", '"bad"', "null", "1", "true"])
def test_tool_argument_errors_allow_retry_and_final_answer(tmp_path, subagent, raw_arguments):
    """主、子循环把真实工具签名错误与坏 JSON 回送模型，修正调用后仍可完成回答。"""
    requests = []
    bad_call = call("search_docs", {})
    bad_call["function"]["arguments"] = raw_arguments

    def handler(**request):
        requests.append(deepcopy(request))
        if len(requests) == 1:
            return response(calls=[bad_call])
        output = json.loads(request["messages"][-1]["content"])
        if len(requests) == 2:
            assert output["ok"] is False and output["error_type"] == "invalid_arguments"
            assert output["error_message"]
            return response(calls=[call("grep_docs", {"pattern": "memory"}, "retry")])
        assert output["hits"][0]["citation"] == "[doc:p1#c1]"
        return response("分层记忆 [doc:p1#c1]")

    hit = SimpleNamespace(paper_id="p1", chunk_id="p1#c1", section_path="Method", text="分层记忆")
    box = MultiSourceToolbox(SimpleNamespace(grep_docs=lambda *args, **kwargs: [hit]))
    llm = client(tmp_path, handler=handler)
    if subagent:
        result = ReadOnlySubagentRunner(llm, box).explore_papers("方法", ["p1"])
        assert result["papers"] == [{"paper_id": "p1", "findings": "分层记忆 [doc:p1#c1]",
                                    "citations": ["doc:p1#c1"]}]
        steps = [step for step in result["subagent_traces"][0]["steps"] if step["kind"] == "tool"]
        assert steps[0]["result"]["error_type"] == "invalid_arguments"
        assert steps[1]["arguments"] == {"pattern": "memory", "paper_ids": ["p1"]}
    else:
        prediction, trace = DynamicHarnessRunner(llm, box).run("方法")
        assert prediction.answer == "分层记忆 [doc:p1#c1]" and trace.tool_steps == 2
        assert len(trace.verified_facts) == 1
        assert next(step for step in trace.steps if step.tool_name == "search_docs").result_summary[
            "error_type"] == "invalid_arguments"
    assert len(requests) == 3 and box.seen_chunk_ids == {"p1#c1"}


@pytest.mark.parametrize("name,arguments", [
    ("explore_papers", {"sub_question": "方法", "paper_ids": ["p1"], "result_id": "bad"}),
    ("explore_papers", {"sub_question": "方法", "paper_ids": ["p1"], "token_budget": 1}),
    ("explore_papers", {}), ("query_sql", "null"), ("query_sql", "{")])
def test_invalid_explore_kwargs_and_sql_json_return_feedback(tmp_path, name, arguments):
    """子代理入口的参数错误不启动探索，SQL 的坏 JSON 不进入白名单 Hook。"""
    bad_call = call(name, arguments)
    if isinstance(arguments, str):
        bad_call["function"]["arguments"] = arguments
    requests = []

    def handler(**request):
        requests.append(deepcopy(request))
        if len(requests) == 1:
            return response(calls=[bad_call])
        error = json.loads(request["messages"][-1]["content"])
        assert error["ok"] is False and error["error_type"] == "invalid_arguments"
        assert error["error_message"]
        if name == "explore_papers":
            assert error["diagnostic_hint"] == "explore_papers 仅接受 sub_question 和 paper_ids 参数。"
        return response("UNANSWERABLE")

    box = FakeToolbox()
    prediction, trace = DynamicHarnessRunner(client(tmp_path, handler=handler), box).run("参数纠错")
    assert prediction.answer == "UNANSWERABLE" and trace.tool_steps == 1
    assert len(requests) == 2 and box.calls == []
    assert not any(step.subagent_traces for step in trace.steps)


def test_cross_source_native_and_json_fallback_with_eval_contract(tmp_path):
    llm = client(tmp_path, [response(calls=[call("query_sql", {"sql": "SELECT score FROM metrics"})]),
        response('```json\n{"tool":"search_docs","arguments":{"query":"memory"}}\n```'),
        response("得分 95 [sql:q1]，方法使用分层记忆 [doc:p1#c1]。")])
    box = FakeToolbox()
    question = EvalQuestion(qid="q1", question="找最高分论文并解释方法", dataset="test", split="dev", gold_answers=[])
    prediction = DynamicHarnessRunner(llm, box).predict(question)
    trace = TurnTrace.model_validate(prediction.metadata["turn_trace"])
    assert [name for name, _ in box.calls] == ["query_sql", "search_docs"]
    assert prediction.qid == "q1" and prediction.baseline == "b4"
    assert prediction.citations == ["[sql:q1]", "[doc:p1#c1]"]
    assert prediction.retrieved_doc_ids == ["p1"] and prediction.retrieved_chunk_ids == ["p1#c1"]
    assert trace.tool_steps == 2 and trace.prompt_tokens == 300 and trace.completion_tokens == 60
    assert prediction.cost_rmb == trace.cost_rmb == 0.0
    assert prediction.sql == "SELECT score FROM metrics" and prediction.metadata["sql_exec_ok"]
    assert len(prediction.metadata["trace"]) == len(trace.steps)
    assert trace.steps[3].rerank_scores == [0.9] and trace.steps[3].filtered_out
    assert box.reset_count == 1


@pytest.mark.parametrize("sql", ["DROP TABLE papers", "DELETE FROM papers", "EXPLAIN QUERY PLAN SELECT 1"])
def test_sql_hook_blocks_before_dispatch(tmp_path, sql):
    llm = client(tmp_path, [response(calls=[call("query_sql", {"sql": sql})]), response("UNANSWERABLE")])
    box = FakeToolbox()
    _, trace = DynamicHarnessRunner(llm, box).run("尝试非法 SQL")
    assert box.calls == [] and trace.tool_steps == 1
    block = next(s for s in trace.steps if s.kind == "hook_block")
    assert block.result_summary["blocked_by"] == "sql_whitelist_hook"
    assert block.result_summary["error_type"] == "forbidden_sql"
    assert pre_tool_hook("query_sql", {"sql": "WITH x AS (SELECT 1) SELECT * FROM x"}) is None


def test_sql_self_heal_records_before_after_and_diagnostic(tmp_path):
    def execute(name, args):
        if "wrong" in args["sql"]:
            return {"ok": False, "error_type": "sql_error", "error_message": "no such column: wrong",
                    "schema_context": [{"table_name": "papers", "columns": [{"name": "score"}]}]}
        return {"ok": True, "rows": [{"score": 95}], "source_id": "sql:q1"}
    llm = client(tmp_path, [response(calls=[call("query_sql", {"sql": "SELECT wrong FROM papers"})]),
        response(calls=[call("query_sql", {"sql": "SELECT score FROM papers"})]), response("95 [sql:q1]")])
    _, trace = DynamicHarnessRunner(llm, FakeToolbox(execute)).run("得分？")
    assert trace.sql_error_count == trace.sql_self_heal_count == 1
    sql_steps = [s for s in trace.steps if s.tool_name == "query_sql"]
    assert sql_steps[0].sql_error["diagnostic"]["schema_context"]
    assert sql_steps[1].sql_self_healed
    assert sql_steps[1].sql_error["before"]["sql"] == "SELECT wrong FROM papers"
    assert sql_steps[1].sql_error["after_sql"] == "SELECT score FROM papers"


def test_loop_breaker_repeat_near_repeat_and_no_progress():
    breaker = LoopBreaker()
    for query in ["Memory METHOD", " memory   method "]:
        assert breaker.check("search_docs", {"query": query}) is None
    assert breaker.check("search_docs", {"query": "memory method"})["action"] == "nudge"
    assert breaker.check("search_docs", {"query": "memory method"})["action"] == "force_stop"
    breaker = LoopBreaker()
    for i in range(2):
        assert breaker.check("grep_docs", {"pattern": str(i)}) is None
    assert breaker.check("read_doc_window", {"chunk_id": "c"})["action"] == "nudge"
    assert breaker.check("list_paper_sections", {"paper_id": "p"})["action"] == "force_stop"
    # 新增证据重置无进展计数；参数键顺序不改变调用签名。
    breaker = LoopBreaker()
    assert breaker.check("grep_docs", {"pattern": "a"}, 0) is None
    assert breaker.check("grep_docs", {"pattern": "b"}, 1) is None
    assert breaker.no_progress == 0


def test_loop_nudges_then_forces_final_without_fourth_dispatch(tmp_path):
    requests = []
    def handler(**request):
        requests.append(deepcopy(request))
        return response("依据已有证据结束 [doc:p1#c1]") if "tools" not in request else response(
            calls=[call("search_docs", {"query": "memory"})])
    box = FakeToolbox()
    prediction, trace = DynamicHarnessRunner(client(tmp_path, handler=handler), box).run("重复检索")
    decisions = [s.result_summary["action"] for s in trace.steps if s.kind == "loop_breaker"]
    assert decisions[:2] == ["nudge", "force_stop"]
    assert len(box.calls) == 3 and "tools" not in requests[-1]
    assert any("切换工具" in m.get("content", "") for m in requests[-2]["messages"])
    assert prediction.answer == "依据已有证据结束 [doc:p1#c1]"


def test_nudge_allows_new_strategy_to_make_progress(tmp_path):
    scripts = [response(calls=[call(name, args)]) for name, args in [
        ("search_docs", {"query": "first"}), ("grep_docs", {"pattern": "second"}),
        ("list_paper_sections", {"paper_id": "p1"}), ("read_doc_window", {"paper_id": "p1", "chunk_id": "c1"})]]
    scripts.append(response("成功切换策略 [doc:p1#c1]"))
    box = FakeToolbox(lambda name, args: {"hits": [{"paper_id": "p1", "chunk_id": "c1", "text": "新证据"}]}
                      if name == "read_doc_window" else {"hits": []})
    _, trace = DynamicHarnessRunner(client(tmp_path, scripts), box).run("探索")
    assert len(box.calls) == 4
    assert [s.result_summary["action"] for s in trace.steps if s.kind == "loop_breaker"] == ["nudge"]
    assert trace.answer == "成功切换策略 [doc:p1#c1]"


def test_compression_preserves_ledger_and_complete_hot_tool_group():
    state = AgentState(question="q", verified_facts=[VerifiedFact(source_id="doc:p#c0", claim="结论")],
                       pending_subgoals=["核查实验"], query_history=["memory"], conflict_notes=["正文与表格冲突"])
    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "q"}]
    for i in range(3):
        messages += [{"role": "assistant", "content": "", "tool_calls": [call("search_docs", {"query": str(i)}, str(i))]},
                     {"role": "tool", "tool_call_id": str(i), "content": "旧原文" * 2000}]
    compact, event = compress_messages(messages, state, threshold_tokens=100)
    assert event["after_tokens"] < event["before_tokens"]
    assert event["saved_tokens"] == event["before_tokens"] - event["after_tokens"]
    assert compact[:2] == messages[:2] and compact[-2:] == messages[-2:]
    ledger = json.loads(compact[2]["content"].split("\n", 1)[1])
    assert ledger["verified_facts"][0]["source_id"] == "doc:p#c0"
    assert ledger["pending_subgoals"] and ledger["query_history"] and ledger["conflict_notes"]
    assert compress_messages(compact, state, threshold_tokens=100000)[1] is None
    # 零热观测也合法，不会因 -0 切片而意外保留整段旧消息。
    cold, event = compress_messages(messages, state, threshold_tokens=100, keep_recent_observations=0)
    assert len(cold) == 3 and event["folded_messages"] == 6


def test_loop_logs_compression_and_preserves_seen_source_ids(tmp_path):
    box = FakeToolbox(lambda name, args: {"hits": [{"paper_id": "p", "chunk_id": args["query"],
                                                        "text": "长段落" * 1200}]})
    scripts = [response(calls=[call("search_docs", {"query": str(i)})]) for i in range(3)]
    scripts.append(response("方法结论 [doc:p#0]"))
    runner = DynamicHarnessRunner(client(tmp_path, scripts), box, compression_threshold_tokens=100,
                                  max_question_tokens=100000)
    _, trace = runner.run("比较方法")
    assert trace.compression_events and all(e["saved_tokens"] > 0 for e in trace.compression_events)
    assert any(s.kind == "compression" for s in trace.steps)
    assert {f.source_id for f in trace.verified_facts} == {"doc:p#0", "doc:p#1", "doc:p#2"}


def test_subagent_concurrency_scope_and_isolated_raw_chunks(tmp_path):
    barrier = threading.Barrier(3)
    def dispatch(name, args):
        assert name == "search_docs"
        assert len(args["paper_ids"]) == 1
        paper = args["paper_ids"][0]
        barrier.wait(timeout=10)
        return {"hits": [{"paper_id": paper, "chunk_id": "c1", "text": f"RAW_{paper}_" * 100}]}
    def handler(**request):
        paper = re_paper(request["messages"][0]["content"])
        if request["messages"][-1]["role"] == "user":
            return response(calls=[call("search_docs", {"query": "method", "paper_ids": ["wrong"]})])
        # 每个线程的上下文中不得混入另外两篇论文的原始块。
        text = json.dumps(request["messages"])
        assert all(f"RAW_{other}_" not in text for other in ["A", "B", "C"] if other != paper)
        return response(f"论文 {paper} 使用分层记忆 [doc:{paper}#c1]")
    llm, box = client(tmp_path, handler=handler), FakeToolbox(dispatch)
    result = ReadOnlySubagentRunner(llm, box).explore_papers("方法差异", ["A", "B", "C"])
    assert [p["paper_id"] for p in result["papers"]] == ["A", "B", "C"]
    assert all(set(p) == {"paper_id", "findings", "citations"} for p in result["papers"])
    assert "RAW_" not in json.dumps(result["papers"])
    assert "RAW_A_" in json.dumps(result["subagent_traces"])
    assert result["prompt_tokens"] == 600 and result["completion_tokens"] == 120
    assert result["cost_rmb"] == 0.0


def re_paper(system):
    return system.split("论文 ", 1)[1].split("，", 1)[0]


def test_main_exposes_explore_and_receives_only_distilled_findings(tmp_path):
    requests = []
    def handler(**request):
        requests.append(deepcopy(request))
        if request["messages"][0]["content"].startswith("只读探索"):
            if request["messages"][-1]["role"] == "user":
                return response(calls=[call("read_doc_window", {"paper_id": "wrong", "chunk_id": "c1"})])
            return response("提纯发现 [doc:p1#c1]")
        if request["messages"][-1]["role"] == "user":
            assert "explore_papers" in [s["function"]["name"] for s in request["tools"]]
            return response(calls=[call("explore_papers", {"sub_question": "方法", "paper_ids": ["p1"]})])
        assert "RAW_SECRET" not in json.dumps(request["messages"])
        return response("最终比较 [doc:p1#c1]")
    box = FakeToolbox(lambda name, args: {"hits": [{"paper_id": args["paper_id"], "chunk_id": "c1",
                                                                  "text": "RAW_SECRET" * 100}]})
    _, trace = DynamicHarnessRunner(client(tmp_path, handler=handler), box).run("比较论文")
    substep = next(s for s in trace.steps if s.kind == "subagent")
    assert set(substep.result_summary) == {"papers"}
    assert "RAW_SECRET" in json.dumps(substep.subagent_traces)
    assert trace.prompt_tokens == 400 and trace.completion_tokens == 80 and trace.cost_rmb == 0


def test_subagent_rejects_sql_and_scopes_all_doc_tools(tmp_path):
    scripts = [response(calls=[call("query_sql", {"sql": "SELECT 1"})]),
               response(calls=[call("list_paper_sections", {"paper_id": "evil"})]), response("未找到证据")]
    box = FakeToolbox(lambda name, args: {"sections": []})
    result = ReadOnlySubagentRunner(client(tmp_path, scripts), box).explore_papers("检查", ["p1"])
    assert box.calls == [("list_paper_sections", {"paper_id": "p1"})]
    assert result["subagent_traces"][0]["steps"][1]["result"]["error_type"] == "readonly_subagent_limit"


def test_step_and_token_hard_limits_including_native_batch(tmp_path):
    requests = []
    def handler(**request):
        requests.append(request)
        return response("收敛 [doc:p1#c1]") if "tools" not in request else response(calls=[
            call("search_docs", {"query": str(i)}, str(i)) for i in range(5)])
    box = FakeToolbox()
    _, trace = DynamicHarnessRunner(client(tmp_path, handler=handler), box, max_tool_steps=2).run("有限探索")
    assert len(box.calls) == trace.tool_steps == 2 and "tools" not in requests[-1]
    # 极小额度不足以发送初始请求，不能为了收敛再突破 Token 上限。
    llm = client(tmp_path / "tiny", handler=lambda **kw: pytest.fail("不应请求模型"))
    pred, tiny = DynamicHarnessRunner(llm, FakeToolbox(), max_question_tokens=1).run("q")
    assert pred.answer == "UNANSWERABLE" and tiny.prompt_tokens == tiny.completion_tokens == 0


def test_trace_roundtrip_and_chinese_cli(tmp_path):
    trace = TurnTrace(qid="q", question="方法？", answer="结论", sql_error_count=1, sql_self_heal_count=1,
        steps=[StepTrace(step_index=0, kind="tool", tool_name="query_sql", arguments={"sql": "SELECT 1"},
                         sql_self_healed=True, filtered_out=[{"chunk_id": "bad"}]),
               StepTrace(step_index=1, kind="compression", compression_event={"saved_tokens": 200}),
               StepTrace(step_index=2, kind="subagent", subagent_traces=[{"paper_id": "p", "findings": "发现"}])])
    logger = TraceLogger(tmp_path / "trace.jsonl")
    logger.append(trace)
    logger.append(TurnTrace(qid="other", question="另一个"))
    assert logger.load() == [trace, TurnTrace(qid="other", question="另一个")]
    output = subprocess.run([sys.executable, "-m", "scholar_harness.harness.trace", str(logger.path),
                             "--qid", "q", "--limit", "1"], capture_output=True, text=True, check=True)
    assert all(word in output.stdout for word in ["路由 harness_loop", "CRAG 剔除", "SQL 自愈", "子代理 p", "压缩节省 200"])
    assert "问题 other" not in output.stdout and output.stderr == ""


def test_explicit_session_memory_and_independent_eval_questions(tmp_path):
    llm = client(tmp_path, [response("第一次"), response("第二次"), response("独立问题")])
    state = AgentState(question="", verified_facts=[VerifiedFact(source_id="doc:p#c", claim="已有结论")])
    runner = DynamicHarnessRunner(llm, FakeToolbox(), state=state)
    _, first = runner.run("先问")
    _, second = runner.run("追问")
    assert first.turn_index == 0 and second.turn_index == 1 and len(state.turn_history) == 2
    fresh = DynamicHarnessRunner(llm, FakeToolbox())
    _, independent = fresh.run("独立问题")
    assert independent.turn_index == 0 and independent.verified_facts == []


@pytest.mark.parametrize("tools", [None, [{"description": "English schema " * 100, "name": "query_sql"}]])
def test_bounded_chat_estimates_messages_and_tools_without_byte_overcount(tools):
    """长英文/JSON 输入仍可调用；额度恰好耗尽时不调用，输出只使用剩余额度。"""
    from scholar_harness.harness.subagent import bounded_chat

    calls = []
    llm = SimpleNamespace(chat=lambda messages, **kwargs: calls.append(kwargs) or "answer")
    messages = [{"role": "user", "content": "English evidence " * 1000 + "科研"}]
    estimated = estimate_messages_tokens(messages)
    if tools is not None:
        estimated += len(json.dumps(tools, ensure_ascii=False).encode("utf-8")) // 3
    # 旧的一字节一 Token 估算会错误拒绝这个本可容纳输入与输出的请求。
    assert estimated + 1000 < len(json.dumps(messages).encode("utf-8"))
    assert bounded_chat(llm, messages, tools, estimated + 1000) == "answer"
    assert calls[-1] == {"tools": tools, "max_tokens": 512}
    assert bounded_chat(llm, messages, tools, estimated + 7) == "answer"
    assert calls[-1]["max_tokens"] == 7
    assert bounded_chat(llm, messages, tools, estimated) is None
    assert len(calls) == 2


def test_harness_default_headroom_matches_yaml_and_python_config():
    """直接构造与配置驱动的主循环使用相同预算和压缩水位。"""
    from scholar_harness.config import HarnessConfig, load_config

    for config in [HarnessConfig(), load_config("configs/default.yaml").harness]:
        assert config.max_question_tokens == 32000 and config.compression_threshold_tokens == 12000
    runner = DynamicHarnessRunner(None, FakeToolbox())
    assert runner.max_question_tokens == runner.subagent.max_question_tokens == 32000
    assert runner.compression_threshold_tokens == 12000


@pytest.mark.parametrize("has_sql", [True, False])
def test_harness_prompt_explains_available_sources_and_concise_answers(tmp_path, has_sql):
    """只读库可用时明确 SQL 分工；文档工具与拒答输出约定在两条路径一致。"""
    requests = []

    def handler(**request):
        requests.append(request)
        return response("UNANSWERABLE\n\n缺少证据。")

    box = FakeToolbox()
    box.has_sql = has_sql
    pred = DynamicHarnessRunner(client(tmp_path, handler=handler), box).predict("问题")
    prompt = requests[0]["messages"][0]["content"]
    assert ("只读 SQLite 数据库" in prompt) is has_sql
    assert ("inspect_schema 与 query_sql" in prompt) is has_sql
    assert all(tool in prompt for tool in ["search_docs", "grep_docs", "list_paper_sections",
                                          "read_doc_window", "explore_papers"])
    assert "准确数字、实体名称或简短短语" in prompt and "只输出 UNANSWERABLE" in prompt
    assert "必须先调用合适的检索或 SQL 工具取证，不得直接拒答" in prompt
    assert "并列列出双方数值、各自口径或实验设置及引用，不要输出 UNANSWERABLE" in prompt
    assert "只有取证后确认仍然证据不足时" in prompt
    assert pred.is_unanswerable and pred.cost_rmb == 0.0


@pytest.mark.parametrize("abstention", ["UNANSWERABLE", " [doc:p0#c0] unanswerable\n\n缺少证据。"])
def test_empty_abstention_nudge_recovers_tool_evidence_and_answer(tmp_path, abstention):
    """首次零证据拒答只补一次取证提醒，模型随后检索并输出可追溯答案。"""
    requests = []

    def handler(**request):
        requests.append(deepcopy(request))
        if len(requests) == 1:
            return response(abstention)
        if len(requests) == 2:
            assert request["messages"][-2] == {"role": "assistant", "content": abstention}
            nudge = request["messages"][-1]
            assert nudge["role"] == "user"
            assert all(text in nudge["content"] for text in ["先调用", "search_docs", "inspect_schema"])
            return response(calls=[call("search_docs", {"query": "方法"})])
        assert len(requests) == 3 and request["messages"][-1]["role"] == "tool"
        return response("分层记忆 [doc:p1#c1]")

    box = FakeToolbox()
    pred, trace = DynamicHarnessRunner(client(tmp_path, handler=handler), box).run("方法？")
    assert pred.answer == "分层记忆 [doc:p1#c1]" and not pred.is_unanswerable
    assert box.calls == [("search_docs", {"query": "方法"})] and trace.tool_steps == 1
    assert [fact.source_id for fact in trace.verified_facts] == ["doc:p1#c1"]
    assert len(requests) == 3 and trace.prompt_tokens == 300 and trace.completion_tokens == 60
    assert pred.cost_rmb == 0.0


def test_empty_abstention_nudge_stops_after_one_retry_per_turn(tmp_path):
    """提醒后仍拒答即正常结束；下一轮重新获得一次提醒机会。"""
    requests = []

    def handler(**request):
        requests.append(deepcopy(request))
        assert len(request["messages"]) <= 4
        return response("UNANSWERABLE")

    box = FakeToolbox()
    runner = DynamicHarnessRunner(client(tmp_path, handler=handler), box)
    for index, question in enumerate(["第一问", "第二问"], 1):
        pred, trace = runner.run(question)
        assert pred.answer == "UNANSWERABLE" and pred.is_unanswerable
        assert len(requests) == index * 2 and len(requests[-1]["messages"]) == 4
        assert trace.tool_steps == 0 and trace.verified_facts == []
        assert [step.kind for step in trace.steps] == ["llm", "llm"]
        assert trace.prompt_tokens == 200 and trace.completion_tokens == 40
    assert box.calls == []


@pytest.mark.parametrize("context", ["supplied_evidence", "fast_path", "memory", "tool_count"])
def test_existing_evidence_or_tool_attempt_skips_empty_abstention_nudge(tmp_path, context):
    """已有外部观测、轮间事实或工具计数时直接接受拒答，不要求重复取证。"""
    state = AgentState(question="问题")
    initial_trace = TurnTrace(qid="q", question=state.question)
    if context == "memory":
        state.verified_facts.append(VerifiedFact(source_id="doc:p1#c1", claim="已有事实"))
    elif context == "tool_count":
        initial_trace.tool_steps = 1
    else:
        # 工具观测不写入账本且工具计数为零，单独验证 trace 中 tool 步骤的排除条件。
        initial_trace.add_step("tool", tool_name="supplied_evidence" if context == "supplied_evidence"
                               else "search_docs", result_summary={"hits": []})
    requests = []

    def handler(**request):
        requests.append(deepcopy(request))
        assert len(requests) == 1
        return response("UNANSWERABLE")

    box = FakeToolbox()
    pred, trace = DynamicHarnessRunner(client(tmp_path, handler=handler), box).run(
        state.question, state=state, initial_trace=initial_trace)
    assert pred.answer == "UNANSWERABLE" and pred.is_unanswerable
    assert len(requests) == 1 and box.calls == []
    assert len([step for step in trace.steps if step.kind == "llm"]) == 1


@pytest.mark.parametrize("route", ["fast_sql", "fast_doc"])
def test_b5_records_fast_path_token_rejection_before_escalation(tmp_path, route):
    """快通道未请求模型时保留明确原因，B5 升级后仍然共享同一题额度。"""
    from scholar_harness.baselines import B5FullScholarHarness
    from scholar_harness.harness.router import ComplexityRouter, RouteDecision

    decision = RouteDecision(route=route, reason="测试指定路径", confidence=1)
    router = ComplexityRouter()
    router.classify = lambda *args, **kwargs: decision
    system = B5FullScholarHarness(client(tmp_path, handler=lambda **kwargs: pytest.fail("不应调用模型")),
        FakeToolbox(), router=router, enable_verifier=False, max_question_tokens=1)
    pred = system.predict("问题")
    assert pred.is_unanswerable and pred.cost_rmb == 0.0
    assert pred.prompt_tokens == pred.completion_tokens == 0
    assert pred.metadata["escalated"] and pred.metadata["final_route"] == "harness_loop"
    assert "剩余 Token 不足" in pred.metadata["route_decision"]["escalation_reason"]
    block = next(step for step in pred.metadata["trace"] if step["kind"] == "hook_block")
    assert block["result_summary"]["blocked_by"] == "token_budget"


@pytest.mark.parametrize("route", ["fast_sql", "fast_doc"])
def test_fast_path_final_prompt_requires_concise_answer(tmp_path, route):
    """两类快通道的最终生成约定相同；SQL 生成阶段仍然只生成查询。"""
    from scholar_harness.harness.router import ComplexityRouter, RouteDecision

    requests = []

    def handler(**request):
        requests.append(request)
        return response("SELECT 42" if route == "fast_sql" and len(requests) == 1 else "42 [sql:q1]")

    state = AgentState(question="问题")
    result = ComplexityRouter().execute_fast_path(state.question, FakeToolbox(),
        client(tmp_path, handler=handler), state,
        RouteDecision(route=route, reason="测试", confidence=1), max_question_tokens=32000)
    assert result.succeeded and result.cost_rmb == 0.0
    prompt = requests[-1]["messages"][0]["content"]
    assert "准确数字、实体名称或简短短语" in prompt and "只输出 UNANSWERABLE" in prompt


def test_fast_sql_synthesis_budget_rejection_keeps_usage_and_evidence(tmp_path):
    """SQL 生成成功但结果过长时，合成阶段记录预算原因，不丢失已用 Token 或证据。"""
    from scholar_harness.harness.router import ComplexityRouter, RouteDecision

    def dispatch(name, args):
        if name == "inspect_schema":
            return {"tables": [{"table_name": "papers", "columns": [{"name": "notes"}]}]}
        return {"ok": True, "rows": [{"notes": "x" * 6000}], "source_id": "sql:q1"}

    llm = client(tmp_path, [response("SELECT notes FROM papers")])
    state = AgentState(question="查询")
    result = ComplexityRouter().execute_fast_path(state.question, FakeToolbox(dispatch), llm, state,
        RouteDecision(route="fast_sql", reason="测试", confidence=1), max_question_tokens=1500)
    assert not result.succeeded and result.decision.escalated
    assert "剩余 Token 不足" in result.decision.escalation_reason
    assert result.prompt_tokens == 100 and result.completion_tokens == 20
    assert state.verified_facts[0].source_id == "sql:q1"
    assert result.steps[-1]["result_summary"]["blocked_by"] == "token_budget"


@pytest.mark.parametrize("baseline", ["b1", "b2", "b3"])
def test_baseline_final_prompts_and_explained_abstention_flags(tmp_path, baseline):
    """三条对照基线在实际生成请求中约定相同简短答案，并统一识别带说明拒答。"""
    from scholar_harness.baselines import B1NaiveVectorRAG, B2PureTextToSQL, B3FixedPipelineRAG
    from scholar_harness.contracts import SQLQueryResult
    from scholar_harness.retrieval import CRAGRelevanceFilter, ScoredChunk, SearchDocsResult

    hit = ScoredChunk(chunk_id="p#c1", paper_id="p", text="evidence", final_score=0.9)
    retrieval = SimpleNamespace(
        search_docs=lambda *args, **kwargs: SearchDocsResult(query="q", mode="hybrid_rerank", hits=[hit]),
        reranker=SimpleNamespace(score=lambda *args: [0.9]), crag_filter=CRAGRelevanceFilter())
    runner = SimpleNamespace(inspect_schema=lambda **kwargs: [],
        query_sql=lambda sql: SQLQueryResult(ok=True, sql=sql, rows=[{"value": 42}]))
    answer = " [doc:p#c1] unanswerable\n\n缺少证据。"
    scripts = {"b1": [answer], "b2": ["SELECT 42", answer], "b3": ["query", "SUFFICIENT", answer]}
    llm = client(tmp_path, [response(text) for text in scripts[baseline]])
    system = {"b1": B1NaiveVectorRAG(retrieval, llm), "b2": B2PureTextToSQL(runner, llm),
              "b3": B3FixedPipelineRAG(retrieval, llm)}[baseline]
    pred = system.predict(EvalQuestion(qid="q", dataset="test", split="dev", question="?", gold_answers=[]))
    prompt = [step for step in pred.metadata["trace"] if step.get("tool") == "llm"][-1]["messages"][0]["content"]
    assert "exact number, entity name, or brief phrase" in prompt
    assert "output only UNANSWERABLE" in prompt and "without filler" in prompt
    assert pred.is_unanswerable and pred.cost_rmb == 0.0
