"""轻量 FastAPI 回放后端与中文两级 Trace UI 单元测试（零云端 API 费用）。"""

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from scholar_harness.contracts import EvalPrediction
from scholar_harness.harness.state import AgentState, VerifiedFact
from scholar_harness.harness.trace import StepTrace, TraceLogger, TurnTrace
from scholar_harness.ui import create_ui_app


def _sample_rich_prediction() -> dict:
    """构造覆盖路由升级、CRAG 筛除、SQL 自愈、子代理、压缩与冲突核验的 B5 预测记录。"""
    trace = TurnTrace(
        qid="b5_rich_01",
        turn_index=1,
        question="对比论文 A 与 SQL 表中模型 X 的 MMLU 分数是否存在冲突？",
        route="fast_sql",
        answer="SQL 显示 MMLU 为 81.4 [sql:q2]，但正文报告为 82.0 [doc:p1#c01]，两者存在冲突 [controlled:c1:b]。",
        citations=["[sql:q2]", "[doc:p1#c01]", "[controlled:c1:b]"],
        steps=[
            StepTrace(
                step_index=0, kind="tool", tool_name="query_sql", stage="fast_sql",
                arguments={"sql": "SELECT score FROM bad_table"},
                result_summary={"ok": False, "error_type": "sql_error", "error_message": "no such table: bad_table",
                                "diagnostic_hint": "请使用 metrics_results 表"},
                sql_error={"sql": "SELECT score FROM bad_table",
                           "diagnostic": {"error_message": "no such table: bad_table", "diagnostic_hint": "请使用 metrics_results 表"}},
                latency_ms=12.5,
            ),
            StepTrace(
                step_index=1, kind="tool", tool_name="query_sql",
                arguments={"sql": "SELECT model, value FROM metrics_results WHERE metric='MMLU'"},
                result_summary={
                    "ok": True, "sql": "SELECT model, value FROM metrics_results WHERE metric='MMLU'",
                    "sql_ref": "sql:q2", "citation": "[sql:q2]", "columns": ["model", "value"],
                    "rows": [{"model": "X", "value": 81.4}], "row_count": 1,
                },
                sql_error={
                    "before": {"sql": "SELECT score FROM bad_table",
                               "diagnostic": {"error_message": "no such table: bad_table"}},
                    "after_sql": "SELECT model, value FROM metrics_results WHERE metric='MMLU'",
                },
                sql_self_healed=True, latency_ms=18.2,
            ),
            StepTrace(
                step_index=2, kind="tool", tool_name="search_docs",
                arguments={"query": "model X MMLU"},
                result_summary={
                    "hits": [{"chunk_id": "p1#c01", "paper_id": "p1", "section_path": "Results",
                              "text": "Model X achieves 82.0 on MMLU.", "citation": "[doc:p1#c01]", "rerank_score": 0.91}],
                    "filtered_out": [{"chunk_id": "p9#c03", "paper_id": "p9", "section_path": "Appendix",
                                      "score": 0.08, "reason": "below_crag_low_threshold"}],
                    "low_confidence_signal": False,
                },
                rerank_scores=[0.91],
                filtered_out=[{"chunk_id": "p9#c03", "paper_id": "p9", "section_path": "Appendix",
                               "score": 0.08, "reason": "below_crag_low_threshold"}],
                latency_ms=42.0,
            ),
            StepTrace(
                step_index=3, kind="subagent", tool_name="explore_papers",
                arguments={"sub_question": "核查论文 p1 的实验口径", "paper_ids": ["p1"]},
                result_summary={"papers": [{"paper_id": "p1", "findings": "正文报告 MMLU=82.0。", "citations": ["doc:p1#c01"]}]},
                subagent_traces=[{
                    "paper_id": "p1", "findings": "正文报告 MMLU=82.0。", "citations": ["doc:p1#c01"],
                    "steps": [{"kind": "tool", "tool_name": "grep_docs", "arguments": {"pattern": "82.0"}, "result": {"hits": []}}],
                    "prompt_tokens": 120, "completion_tokens": 35, "cost_rmb": 0.0,
                }],
                latency_ms=85.0, prompt_tokens=120, completion_tokens=35,
            ),
            StepTrace(
                step_index=4, kind="compression",
                compression_event={"triggered": True, "before_tokens": 12800, "after_tokens": 3200,
                                   "saved_tokens": 9600, "folded_messages": 6},
                latency_ms=1.5,
            ),
        ],
        verified_facts=[
            VerifiedFact(source_id="controlled:c1:b", claim="补充表声称 MMLU=82.0", snippet="补充表声称 MMLU=82.0"),
        ],
        conflict_notes=["表格 81.4 与正文 82.0 不一致"],
        compression_events=[{"triggered": True, "before_tokens": 12800, "after_tokens": 3200,
                             "saved_tokens": 9600, "folded_messages": 6}],
        sql_error_count=1, sql_self_heal_count=1, tool_steps=4,
        total_latency_ms=260.4, prompt_tokens=900, completion_tokens=150, cost_rmb=0.0021,
    )
    pred = EvalPrediction(
        qid=trace.qid, baseline="b5", provider="mock", model="mock-b5",
        answer=trace.answer, citations=trace.citations, latency_ms=trace.total_latency_ms,
        prompt_tokens=trace.prompt_tokens, completion_tokens=trace.completion_tokens, cost_rmb=trace.cost_rmb,
        metadata={
            "turn_trace": trace.model_dump(mode="json"),
            "trace": [s.model_dump(mode="json") for s in trace.steps],
            "route": "fast_sql",
            "final_route": "harness_loop",
            "escalated": True,
            "route_decision": {"route": "fast_sql", "reason": "直接结构化统计可走 SQL", "confidence": 0.9,
                               "escalated": True, "escalation_reason": "快通道 SQL 报错，升级动态循环自愈"},
            "citation_precision": 1.0,
            "sentence_faithfulness": 1.0,
            "conflict_detected": True,
            "abstained": False,
            "verification": {
                "original_answer": trace.answer,
                "verified_answer": trace.answer,
                "sentence_checks": [{
                    "sentence": trace.answer, "citations": ["sql:q2", "doc:p1#c01"],
                    "valid_citations": ["sql:q2", "doc:p1#c01"], "invalid_citations": [], "supported": True,
                }],
                "citation_precision": 1.0, "sentence_faithfulness": 1.0,
                "conflicts": [{
                    "topic": "Model X MMLU", "source_a": "sql:q2", "value_a": "81.4",
                    "source_b": "doc:p1#c01", "value_b": "82.0", "description": "表文报分存在 0.6 分差",
                }],
                "conflict_detected": True, "abstained": False, "abstention_reason": None,
            },
        },
    )
    return pred.model_dump(mode="json")


def _sample_abstain_prediction() -> dict:
    """构造触发证据不足校准拒答的预测样本。"""
    trace = TurnTrace(
        qid="b5_abstain_01", question="库外模型 Z 的未公开指标是多少？", route="fast_doc",
        answer="UNANSWERABLE", tool_steps=1, total_latency_ms=45.0,
    )
    return EvalPrediction(
        qid=trace.qid, baseline="b5", provider="mock", model="mock-b5",
        answer="UNANSWERABLE", is_unanswerable=True, latency_ms=45.0,
        metadata={
            "turn_trace": trace.model_dump(mode="json"),
            "route": "fast_doc", "final_route": "fast_doc", "escalated": False,
            "abstained": True, "conflict_detected": False,
            "verification": {
                "original_answer": "UNANSWERABLE", "verified_answer": "UNANSWERABLE",
                "abstained": True, "abstention_reason": "当前观测证据为空，缺少关键指标记录。",
            },
        },
    ).model_dump(mode="json")


class _MockB5Runner:
    """最小模拟 B5 runner：验证多轮 AgentState 延续、重置记忆与轨迹追加。"""

    def run(self, question: str, *, state: AgentState):
        turn_idx = len(state.turn_history)
        state.verified_facts.append(VerifiedFact(
            source_id=f"doc:mock#c{turn_idx}", claim=f"事实#{turn_idx}: {question}", snippet=f"原文片段 {question}",
        ))
        answer = f"第 {turn_idx + 1} 轮回答：{question} [doc:mock#c{turn_idx}]"
        state.turn_history.append({"question": question, "answer": answer})
        trace = TurnTrace(
            qid=f"live_t{turn_idx}", turn_index=turn_idx, question=question,
            route="fast_doc" if turn_idx == 0 else "harness_loop", answer=answer,
            citations=[f"[doc:mock#c{turn_idx}]"],
            steps=[StepTrace(step_index=0, kind="tool", tool_name="search_docs",
                             arguments={"query": question},
                             result_summary={"hits": [{"chunk_id": f"mock#c{turn_idx}", "paper_id": "mock",
                                                       "section_path": "Method", "text": f"原文片段 {question}",
                                                       "citation": f"[doc:mock#c{turn_idx}]", "rerank_score": 0.88}]})],
            verified_facts=list(state.verified_facts), tool_steps=1, total_latency_ms=15.0,
            prompt_tokens=100, completion_tokens=30, cost_rmb=0.0,
        )
        pred = EvalPrediction(
            qid=trace.qid, baseline="b5", provider="mock", model="mock-b5",
            answer=answer, citations=trace.citations, latency_ms=15.0,
            prompt_tokens=100, completion_tokens=30, cost_rmb=0.0,
            metadata={"turn_trace": trace.model_dump(mode="json"), "route": trace.route,
                      "final_route": trace.route, "escalated": False,
                      "agent_state": state.model_dump(mode="json")},
        )
        return pred, trace


def test_index_and_health_replay_and_interactive(tmp_path):
    """首页返回中文工作台标志；健康检查在纯回放与实时模式下分别准确报告状态。"""
    run_dir = tmp_path / "runs" / "demo"
    run_dir.mkdir(parents=True)
    (run_dir / "predictions.jsonl").write_text(json.dumps(_sample_abstain_prediction()) + "\n", encoding="utf-8")

    replay_client = TestClient(create_ui_app(trace_dirs=[tmp_path / "runs"],
                                             session_trace_path=tmp_path / "sessions.jsonl"))
    home = replay_client.get("/")
    assert home.status_code == 200
    for landmark in ("Scholar-Harness-RAG 两级 Trace 可视化回放台", "CRAG 筛除干扰块",
                     "SQL 自愈前后对比", "只读 Sub-agent", "重置记忆"):
        assert landmark in home.text

    health = replay_client.get("/api/health").json()
    assert health == {"status": "ok", "interactive_ready": False, "trace_files_count": 1}
    assert replay_client.post("/api/ask", json={"question": "test"}).status_code == 503

    live_client = TestClient(create_ui_app(runner=_MockB5Runner(), trace_dirs=[tmp_path / "runs"],
                                           session_trace_path=tmp_path / "sessions.jsonl"))
    assert live_client.get("/api/health").json()["interactive_ready"] is True


def test_parse_predictions_and_turn_traces_and_filters(tmp_path):
    """同时解析 predictions.jsonl、TurnTrace traces.jsonl 与旧包装行，并支持路由和关键词过滤。"""
    run_dir = tmp_path / "runs" / "b5_demo"
    run_dir.mkdir(parents=True)

    # 1) EvalPrediction predictions.jsonl（2 条：冲突+自愈+压缩+子代理，以及拒答）
    pred_file = run_dir / "predictions.jsonl"
    pred_file.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in [_sample_rich_prediction(), _sample_abstain_prediction()]) + "\n",
        encoding="utf-8",
    )
    # 2) TurnTrace + 旧版包装格式 traces.jsonl
    trace_file = run_dir / "traces.jsonl"
    t0 = TurnTrace(qid="tt_01", question="简单查询", route="fast_sql", answer="42 [sql:q1]", tool_steps=1,
                   total_latency_ms=11.0)
    wrapped = {"qid": "legacy_02", "steps": [{"tool": "search_docs", "stage": "retrieve",
               "result": {"hits": [{"chunk_id": "p2#c1", "paper_id": "p2", "text": "legacy hit"}]}}]}
    trace_file.write_text(t0.model_dump_json() + "\n" + json.dumps(wrapped, ensure_ascii=False) + "\n", encoding="utf-8")

    client = TestClient(create_ui_app(trace_dirs=[tmp_path / "runs"], session_trace_path=tmp_path / "sessions.jsonl"))
    files = client.get("/api/traces/files").json()["files"]
    assert len(files) == 2

    pred_id = next(f["file_id"] for f in files if f["label"].endswith("predictions.jsonl"))
    trace_id = next(f["file_id"] for f in files if f["label"].endswith("traces.jsonl"))

    # 列表与路由筛选：escalated / conflict / abstained / fast_doc / 关键词 q
    assert client.get("/api/traces/list", params={"file_id": pred_id}).json()["total"] == 2
    assert [i["qid"] for i in client.get("/api/traces/list", params={"file_id": pred_id, "route": "escalated"}).json()["items"]] == ["b5_rich_01"]
    assert [i["qid"] for i in client.get("/api/traces/list", params={"file_id": pred_id, "route": "conflict"}).json()["items"]] == ["b5_rich_01"]
    assert [i["qid"] for i in client.get("/api/traces/list", params={"file_id": pred_id, "route": "abstained"}).json()["items"]] == ["b5_abstain_01"]
    assert [i["qid"] for i in client.get("/api/traces/list", params={"file_id": pred_id, "q": "未公开"}).json()["items"]] == ["b5_abstain_01"]

    # 详情规范化：覆盖自愈、CRAG 剔除、子代理、压缩、核验与证据索引
    detail = client.get("/api/traces/detail", params={"file_id": pred_id, "index": 0}).json()
    assert detail["route"] == "fast_sql"
    assert detail["final_route"] == "harness_loop"
    assert detail["escalated"] is True
    assert detail["sql_self_heal_count"] == 1
    assert detail["compression_saved_tokens"] == 9600
    assert detail["conflict_detected"] is True
    assert detail["steps"][1]["sql_self_healed"] is True
    assert len(detail["steps"][2]["filtered_out"]) == 1
    assert len(detail["steps"][3]["subagent_traces"]) == 1
    assert detail["steps"][4]["compression_event"]["saved_tokens"] == 9600
    assert detail["verification"]["conflicts"][0]["value_a"] == "81.4"
    assert set(detail["evidence_map"]) >= {"sql:q2", "doc:p1#c01", "controlled:c1:b"}

    # TurnTrace 与旧包装格式均可正常解析
    tt_list = client.get("/api/traces/list", params={"file_id": trace_id}).json()["items"]
    assert [i["qid"] for i in tt_list] == ["tt_01", "legacy_02"]
    legacy_detail = client.get("/api/traces/detail", params={"file_id": trace_id, "index": 1}).json()
    assert legacy_detail["steps"][0]["tool_name"] == "search_docs"
    assert "doc:p2#c1" in legacy_detail["evidence_map"]

    # 越界与路径穿越保护
    assert client.get("/api/traces/detail", params={"file_id": "../etc/passwd", "index": 0}).status_code == 404
    assert client.get("/api/traces/detail", params={"file_id": pred_id, "index": 99}).status_code == 404


def test_interactive_ask_multiturn_reset_and_session_log(tmp_path):
    """POST /api/ask 维持多轮会话状态、支持重置记忆，并把 TurnTrace 追加落盘供回放。"""
    session_log = tmp_path / "ui_sessions.jsonl"
    client = TestClient(create_ui_app(runner=_MockB5Runner(), trace_dirs=[], session_trace_path=session_log))

    r1 = client.post("/api/ask", json={"question": "第一轮问题", "session_id": "s1"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["turn_index"] == 0
    assert d1["session_turns"] == 1
    assert "doc:mock#c0" in d1["evidence_map"]

    # 同 session_id 第二轮延续工作记忆
    r2 = client.post("/api/ask", json={"question": "追问它的原理", "session_id": "s1"})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["turn_index"] == 1
    assert d2["session_turns"] == 2
    assert len(d2["verified_facts"]) == 2

    # reset_memory=True 清空该会话状态，轮次归零
    r3 = client.post("/api/ask", json={"question": "全新话题", "session_id": "s1", "reset_memory": True})
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["turn_index"] == 0
    assert d3["session_turns"] == 1
    assert len(d3["verified_facts"]) == 1

    # 会话轨迹已持久化为合法 TurnTrace JSONL，且立即可通过 /api/traces/* 回放
    logged = TraceLogger(session_log).load()
    assert len(logged) == 3
    files = client.get("/api/traces/files").json()["files"]
    assert len(files) == 1 and files[0]["count"] == 3
    replayed = client.get("/api/traces/detail", params={"file_id": files[0]["file_id"], "index": 1}).json()
    assert replayed["question"] == "追问它的原理"


@pytest.mark.skipif(not Path("/home/wzh/scholar-harness-rag/eval/runs/m3_real_pilot_check_v2").exists(),
                    reason="本机未找到真实 pilot 轨迹目录")
def test_replay_real_pilot_traces():
    """真实 B1~B5 评测归档文件均可直接加载并规范化回放。"""
    pilot = Path("/home/wzh/scholar-harness-rag/eval/runs/m3_real_pilot_check_v2")
    client = TestClient(create_ui_app(trace_dirs=[pilot]))
    files = client.get("/api/traces/files").json()["files"]
    assert len(files) >= 10
    for f in files[:6]:
        items = client.get("/api/traces/list", params={"file_id": f["file_id"]}).json()["items"]
        assert len(items) == f["count"]
        if items:
            detail = client.get("/api/traces/detail", params={"file_id": f["file_id"], "index": 0}).json()
            assert detail["qid"] == items[0]["qid"]
            assert isinstance(detail["steps"], list)
