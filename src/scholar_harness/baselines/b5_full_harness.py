"""B5 完整系统：入口路由、可接续动态探索和输出前句级核验。

单题 predict 使用独立账本；run_session 在同一 AgentState 上逐轮运行。
消融开关直接控制实际执行路径，完整轨迹同时保存在预测元数据中。
"""

import re
from time import perf_counter

from scholar_harness.baselines.b4_dynamic_harness import B4DynamicHarnessRAG
from scholar_harness.harness.router import ComplexityRouter, RouteDecision
from scholar_harness.harness.state import AgentState
from scholar_harness.harness.trace import StepTrace, TurnTrace
from scholar_harness.tools.toolbox import supplied_evidence
from scholar_harness.verifier import (
    SelfRAGVerifier,
    build_observed_evidence,
    extract_citations,
)


class B5FullScholarHarness(B4DynamicHarnessRAG):
    """复用 B4 工具和护栏；快通道失败不重置状态、不重复记账。"""

    def __init__(self, client, toolbox, *, enable_router=True, enable_verifier=True,
                 enable_subagent=True, enable_compression=True, enable_crag=True,
                 router=None, verifier=None, **runner_options):
        super().__init__(client, toolbox, enable_subagent=enable_subagent,
                         enable_compression=enable_compression, **runner_options)
        self.enable_router, self.enable_verifier = enable_router, enable_verifier
        self.enable_crag = enable_crag
        self.toolbox.enable_crag = enable_crag
        self.router = router or ComplexityRouter()
        self.verifier = verifier or SelfRAGVerifier()

    def run(self, question, *, qid=None, state=None):
        """同轮快慢路径共用工具账本；核验后再提交最终答案与日志。"""
        started = perf_counter()
        text = question if isinstance(question, str) else question.question
        qid = qid or ("question" if isinstance(question, str) else question.qid)
        state = state if state is not None else self.session_state
        state = state if state is not None else AgentState(question=text)
        self.state, state.question = state, text
        turn_index = len(state.turn_history)
        # 历史 SQL 来源必须保持唯一；独立单轮继续沿用熟悉的 sql:q1。
        self.toolbox.reset_turn(sql_namespace=f"t{turn_index}_" if turn_index else "")
        decision = (self.router.classify(text, has_sql=self.toolbox.has_sql,
                    turn_history=state.turn_history) if self.enable_router else
                    RouteDecision(route="harness_loop", reason="路由消融：全部进入动态循环", confidence=1))
        trace = TurnTrace(qid=qid, turn_index=turn_index, question=text, route=decision.route)
        provided = supplied_evidence(text)
        if provided:
            state.observe("supplied_evidence", {}, provided)
            trace.add_step("tool", stage="user_supplied", tool_name="supplied_evidence",
                           result_summary=provided)
            trace.tool_steps = 1
        fast = None
        if decision.route != "harness_loop":
            fast = self.router.execute_fast_path(text, self.toolbox, self.client, state, decision,
                max_question_tokens=self.max_question_tokens, max_tool_steps=self.max_tool_steps)
            trace.steps = [StepTrace.model_validate(s) for s in fast.steps]
            trace.tool_steps = sum(s.kind == "tool" for s in trace.steps)
            trace.sql_error_count = sum(s.tool_name == "query_sql" and
                s.result_summary.get("error_type") == "sql_error" for s in trace.steps if s.kind == "tool")
            trace.prompt_tokens, trace.completion_tokens = fast.prompt_tokens, fast.completion_tokens
            trace.cost_rmb = fast.cost_rmb
        if fast is not None and fast.succeeded:
            trace.answer = fast.answer
            state.turn_history.append({"question": text, "answer": trace.answer})
        else:
            # B4 的 run 会写日志；这里先关闭内部提交，确保每轮只落一份核验后轨迹。
            logger, self.trace_logger = self.trace_logger, None
            try:
                _, trace = super().run(question, qid=qid, state=state,
                                       initial_trace=trace, reset_turn=False)
            finally:
                self.trace_logger = logger
        verification = None
        if self.enable_verifier:
            # 失败 SQL 的诊断不是证据；历史成功证据由有来源的结构化账本保留。
            sql_rows = {key: value for key, value in self.toolbox.seen_sql_refs.items()
                        if value.get("ok") and value.get("rows")}
            evidence = build_observed_evidence(state.verified_facts, sql_rows)
            # 账本摘要为压缩服务；句级核验必须使用本轮工具实际返回的完整文本。
            for step in trace.steps:
                result = step.result_summary
                if not isinstance(result, dict):
                    continue
                for hit in result.get("hits", result.get("chunks", [])):
                    source = hit.get("source_id") or hit.get("citation", "").strip("[]")
                    if source:
                        evidence[source] = hit.get("text", hit.get("snippet", ""))
            # 冲突核对限于本轮观测及草稿实际引用的历史证据；无关旧轮表格不参与配对。
            current_sources = set(sql_rows) | set(extract_citations(trace.answer))
            for step in trace.steps:
                if isinstance(step.result_summary, dict):
                    result = step.result_summary
                    current_sources.update(f["source_id"] for f in result.get("verified_facts", []))
                    current_sources.update(h.get("source_id") or h.get("citation", "").strip("[]")
                                           for h in result.get("hits", result.get("chunks", [])))
            evidence = {source: value for source, value in evidence.items() if source in current_sources}

            def supplement(query):
                """最多一次补查，仍受本轮工具步数限制，观测进入同一轨迹。"""
                if trace.tool_steps >= self.max_tool_steps:
                    return {}
                before = perf_counter()
                result = self.toolbox.dispatch("search_docs", {"query": query, "top_k": 5})
                state.observe("search_docs", {"query": query}, result)
                trace.tool_steps += 1
                trace.add_step("tool", stage="verifier_supplement", tool_name="search_docs",
                    arguments={"query": query, "top_k": 5}, result_summary=result,
                    filtered_out=result.get("filtered_out", []),
                    rerank_scores=[h.get("rerank_score") for h in result.get("hits", [])],
                    latency_ms=(perf_counter() - before) * 1000)
                return {h["citation"].strip("[]"): h["text"] for h in result.get("hits", [])}

            verification = self.verifier.verify(trace.answer, evidence,
                conflict_notes=state.conflict_notes, supplemental_search_fn=supplement)
            trace.answer = verification.verified_answer
        state.turn_history[-1]["answer"] = trace.answer
        trace.verified_facts, trace.conflict_notes = list(state.verified_facts), list(state.conflict_notes)
        trace.citations = list(dict.fromkeys(re.findall(r"\[(?:doc|sql|controlled):[^\]]+\]", trace.answer)))
        trace.total_latency_ms = (perf_counter() - started) * 1000
        prediction = trace.to_prediction(self.client)
        prediction.baseline = "b5"
        prediction.metadata.update(route=decision.route, escalated=decision.escalated,
            final_route="harness_loop" if decision.escalated else decision.route,
            route_decision=decision.model_dump(mode="json"),
            citation_precision=verification.citation_precision if verification else None,
            sentence_faithfulness=verification.sentence_faithfulness if verification else None,
            conflict_detected=verification.conflict_detected if verification else None,
            abstained=verification.abstained if verification else prediction.is_unanswerable,
            compression_events=trace.compression_events,
            agent_state=state.model_dump(mode="json"),
            verification=verification.model_dump(mode="json") if verification else None,
            ablations={name: getattr(self, name) for name in ["enable_router", "enable_verifier",
                "enable_subagent", "enable_compression", "enable_crag"]})
        if self.trace_logger is not None:
            self.trace_logger.append(trace)
        return prediction, trace

    def run_session(self, questions, *, state=None):
        """一次调用代表一个独立会话；四轮追问共享事实、指代历史和压缩策略。"""
        state = state if state is not None else AgentState(question="")
        return [self.run(question, qid=f"turn_{index}" if isinstance(question, str) else None,
                         state=state)[0] for index, question in enumerate(questions)]
