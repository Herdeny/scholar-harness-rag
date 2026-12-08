"""Turn/Step 两级轨迹：每行一轮 JSON，子代理原始观测仅放在子轨迹中。"""

import argparse
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from scholar_harness.answers import is_unanswerable_text
from scholar_harness.contracts import EvalPrediction
from scholar_harness.harness.state import VerifiedFact


class StepTrace(BaseModel):
    """单步事件；SQL 错误保存原查询，成功重试显式标记自愈。"""
    step_index: int
    kind: Literal["llm", "tool", "subagent", "compression", "hook_block", "loop_breaker"]
    tool_name: str | None = None
    stage: str | None = None
    arguments: dict = Field(default_factory=dict)
    result_summary: dict | str = Field(default_factory=dict)
    rerank_scores: list = Field(default_factory=list)
    filtered_out: list = Field(default_factory=list)
    sql_error: dict | None = None
    sql_self_healed: bool = False
    compression_event: dict | None = None
    subagent_traces: list[dict] = Field(default_factory=list)
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class TurnTrace(BaseModel):
    """整轮答案及总量；steps 保留观测细节，顶层字段用于评测与回放统计。"""
    qid: str
    turn_index: int = 0
    question: str
    route: str = "harness_loop"
    answer: str = ""
    citations: list[str] = Field(default_factory=list)
    steps: list[StepTrace] = Field(default_factory=list)
    verified_facts: list[VerifiedFact] = Field(default_factory=list)
    conflict_notes: list[str] = Field(default_factory=list)
    compression_events: list[dict] = Field(default_factory=list)
    sql_error_count: int = 0
    sql_self_heal_count: int = 0
    tool_steps: int = 0
    total_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_rmb: float = 0.0

    def add_step(self, kind: str, **fields) -> StepTrace:
        """集中分配步骤序号，压缩、拦截和模型调用也计入事件顺序。"""
        step = StepTrace(step_index=len(self.steps), kind=kind, **fields)
        self.steps.append(step)
        return step

    def to_prediction(self, client) -> EvalPrediction:
        """将本轮测量无损映射到评测契约，元数据保留完整轨迹及步骤副本。"""
        doc_ids = [f.source_id for f in self.verified_facts if f.source_id.startswith("doc:")]
        sql_steps = [s for s in self.steps if s.tool_name == "query_sql" and s.kind in {"tool", "hook_block"}]
        metadata = {"turn_trace": self.model_dump(mode="json"),
                    "trace": [s.model_dump(mode="json") for s in self.steps], "tool_steps": self.tool_steps,
                    "sql_error_count": self.sql_error_count,
                    "sql_self_heal_count": self.sql_self_heal_count}
        if sql_steps:
            metadata.update(sql_first_pass_ok=bool(sql_steps[0].result_summary.get("ok")),
                            sql_exec_ok=bool(sql_steps[-1].result_summary.get("ok")))
        return EvalPrediction(qid=self.qid, baseline="b4", provider=client.provider, model=client.model,
            answer=self.answer, citations=self.citations, is_unanswerable=is_unanswerable_text(self.answer),
            retrieved_doc_ids=list(dict.fromkeys(s[4:].split("#")[0] for s in doc_ids)),
            retrieved_chunk_ids=list(dict.fromkeys(s[4:] for s in doc_ids)),
            sql=sql_steps[-1].arguments.get("sql") if sql_steps else None,
            latency_ms=self.total_latency_ms, prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens, cost_rmb=self.cost_rmb, metadata=metadata)


class TraceLogger:
    """追加式 JSONL 日志；不覆盖历史轮次，加载时还原 Pydantic 模型。"""

    def __init__(self, path):
        self.path = Path(path)

    def append(self, trace: TurnTrace):
        """确保目录存在后一次写入完整 JSON 行。"""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(trace.model_dump_json() + "\n")

    def load(self) -> list[TurnTrace]:
        """忽略空行；损坏日志直接抛出解析异常，避免静默丢失评测证据。"""
        return [TurnTrace.model_validate_json(line) for line in
                self.path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv=None):
    """命令行以中文展示路由、工具、CRAG、自愈、子代理与压缩节省量。"""
    parser = argparse.ArgumentParser(description="查看 Harness 两级 JSONL 轨迹")
    parser.add_argument("path")
    parser.add_argument("--qid")
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args(argv)
    turns = [t for t in TraceLogger(args.path).load() if not args.qid or t.qid == args.qid]
    for turn in turns[:args.limit]:
        print(f"问题 {turn.qid} / 轮次 {turn.turn_index} / 路由 {turn.route}")
        print(f"答案：{turn.answer}\nSQL 报错 {turn.sql_error_count} 次，自愈 {turn.sql_self_heal_count} 次")
        for step in turn.steps:
            print(f"  步骤 {step.step_index} {step.kind} {step.tool_name or ''} {step.arguments}")
            if step.filtered_out:
                print(f"    CRAG 剔除：{step.filtered_out}")
            if step.sql_error or step.sql_self_healed:
                print(f"    SQL 自愈转换：{step.sql_error or '重写成功'}")
            for paper in step.subagent_traces:
                print(f"    子代理 {paper['paper_id']}：{paper['findings']}")
            if step.compression_event:
                print(f"    压缩节省 {step.compression_event['saved_tokens']} Token")


if __name__ == "__main__":
    main()
