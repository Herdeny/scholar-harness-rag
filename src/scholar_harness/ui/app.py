"""轻量 FastAPI 后端：提供两级 Trace 规范化回放接口与可选多轮实时问答入口。

默认 `--provider none` 启动纯轨迹回放模式（零 GPU / 零云端 API 开销）；
传入 `--provider local_vllm|deepseek_api|mock` 时挂载 B5FullScholarHarness。
"""

import argparse
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel

from scholar_harness.answers import is_unanswerable_text
from scholar_harness.config import load_config
from scholar_harness.harness.state import AgentState
from scholar_harness.harness.trace import TraceLogger, TurnTrace

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
FALLBACK_RUNS_DIR = Path("/home/wzh/scholar-harness-rag/eval/runs")
FALLBACK_DATA_DIR = Path("/home/wzh/scholar-harness-rag/data/processed")
TRACE_FILENAMES = {"predictions.jsonl", "traces.jsonl"}
SUMMARY_KEYS = (
    "index", "qid", "question", "answer", "baseline", "provider", "route", "final_route",
    "escalated", "tool_steps", "sql_error_count", "sql_self_heal_count", "conflict_detected",
    "abstained", "compression_count", "total_latency_ms", "prompt_tokens", "completion_tokens", "cost_rmb",
)


class AskRequest(BaseModel):
    """实时问答请求体；同一 session_id 复用 AgentState，支持多轮指代追问。"""

    question: str
    session_id: str | None = None
    reset_memory: bool = False


def _clean_source(source: str) -> str:
    """去掉方括号，统一作为 evidence_map 主键。"""
    return source.strip().strip("[]")


def _normalize_step(raw: dict, idx: int) -> dict:
    """将 B1~B5 及旧版步骤字典规范为前端统一的 StepTrace 结构。"""
    tool_name = raw.get("tool_name") or raw.get("tool")
    kind = raw.get("kind") or ("llm" if tool_name == "llm" else "tool")
    rs = raw["result_summary"] if "result_summary" in raw else raw.get("result", raw)
    # 兼容 B3 将检索返回嵌套在 result 字段中的情况，统一提取 CRAG 剔除块与精排分。
    inner = rs.get("result") if isinstance(rs, dict) and isinstance(rs.get("result"), dict) else rs
    filtered = raw.get("filtered_out") or (inner.get("filtered_out") if isinstance(inner, dict) else []) or []
    rerank = raw.get("rerank_scores") or (
        [h.get("rerank_score") for h in inner.get("hits", []) if isinstance(h, dict) and h.get("rerank_score") is not None]
        if isinstance(inner, dict) else []
    )
    return {
        "step_index": raw.get("step_index", idx), "kind": kind, "tool_name": tool_name,
        "stage": raw.get("stage"), "arguments": raw.get("arguments") or {}, "result_summary": rs,
        "rerank_scores": rerank, "filtered_out": filtered, "sql_error": raw.get("sql_error"),
        "sql_self_healed": bool(raw.get("sql_self_healed", False)),
        "compression_event": raw.get("compression_event"),
        "subagent_traces": raw.get("subagent_traces") or [],
        "latency_ms": float(raw.get("latency_ms") or 0.0),
        "prompt_tokens": int(raw.get("prompt_tokens") or 0),
        "completion_tokens": int(raw.get("completion_tokens") or 0),
    }


def _collect_evidence(steps: list[dict], verified_facts: list[dict]) -> dict[str, dict]:
    """聚合本轮所有文档命中、SQL 结果表与受控/账本事实，供前端点击引用即时展开。"""
    evidence: dict[str, dict] = {}

    def ingest_fact(fact: dict):
        sid = _clean_source(fact.get("source_id", ""))
        if sid and sid not in evidence:
            kind = "controlled" if sid.startswith("controlled:") else ("sql" if sid.startswith("sql:") else "doc")
            evidence[sid] = {"source_id": sid, "kind": kind, "claim": fact.get("claim", ""),
                             "text": fact.get("snippet") or fact.get("claim") or ""}

    def ingest(payload):
        if not isinstance(payload, dict):
            return
        if isinstance(payload.get("result"), dict):
            ingest(payload["result"])
        for hit in payload.get("hits") or payload.get("chunks") or payload.get("matches") or []:
            if not isinstance(hit, dict):
                continue
            sid = _clean_source(hit.get("source_id") or hit.get("citation") or "")
            if not sid and hit.get("chunk_id"):
                cid = hit["chunk_id"]
                sid = f"doc:{cid}" if "#" in cid else f"doc:{hit.get('paper_id', '')}#{cid}"
            if sid:
                evidence[sid] = {
                    "source_id": sid, "kind": "doc", "paper_id": hit.get("paper_id", ""),
                    "chunk_id": hit.get("chunk_id", ""), "title": hit.get("title", ""),
                    "section_path": hit.get("section_path", ""), "rerank_score": hit.get("rerank_score"),
                    "text": hit.get("text") or hit.get("snippet") or "",
                }
        sql_ref = _clean_source(payload.get("sql_ref") or payload.get("source_id") or "")
        if sql_ref.startswith("sql:") and "rows" in payload:
            rows = payload.get("rows") or []
            evidence[sql_ref] = {
                "source_id": sql_ref, "kind": "sql", "sql": payload.get("sql", ""),
                "ok": bool(payload.get("ok", True)), "columns": payload.get("columns") or [],
                "rows": rows, "row_count": payload.get("row_count", len(rows)),
                "text": json.dumps(rows, ensure_ascii=False),
            }
        for fact in payload.get("verified_facts") or []:
            ingest_fact(fact)

    for step in steps:
        ingest(step.get("result_summary"))
        for sub in step.get("subagent_traces") or []:
            for sub_step in sub.get("steps") or []:
                ingest(sub_step.get("result"))
    for fact in verified_facts:
        ingest_fact(fact)
    return evidence


def normalize_record(raw: dict, index: int = 0) -> dict:
    """兼容 EvalPrediction、TurnTrace 与包装 JSONL，统一转为两级回放视图数据。"""
    md = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
    tt = md.get("turn_trace") if isinstance(md.get("turn_trace"), dict) else (
        raw.get("turn_trace") if isinstance(raw.get("turn_trace"), dict) else raw)
    raw_steps = tt.get("steps") or md.get("trace") or raw.get("steps") or []
    steps = [_normalize_step(s, i) for i, s in enumerate(raw_steps) if isinstance(s, dict)]

    rd = md.get("route_decision") if isinstance(md.get("route_decision"), dict) else None
    route = md.get("route") or (rd or {}).get("route") or tt.get("route") or raw.get("baseline") or "harness_loop"
    escalated = bool(md.get("escalated") or (rd or {}).get("escalated", False))
    ver = md.get("verification") if isinstance(md.get("verification"), dict) else None
    state = md.get("agent_state") if isinstance(md.get("agent_state"), dict) else {}
    facts = tt.get("verified_facts") or state.get("verified_facts") or []
    conflicts = tt.get("conflict_notes") or state.get("conflict_notes") or []
    comp = md.get("compression_events") or tt.get("compression_events") or [
        s["compression_event"] for s in steps if s.get("compression_event")]
    answer = raw.get("answer") if "answer" in raw else tt.get("answer", "")
    tool_steps = tt.get("tool_steps", md.get("tool_steps"))
    if tool_steps is None:
        tool_steps = sum(1 for s in steps if s["kind"] in {"tool", "subagent", "hook_block"})

    return {
        "index": index, "qid": raw.get("qid") or tt.get("qid") or f"turn_{index}",
        "turn_index": int(tt.get("turn_index") or 0),
        "question": tt.get("question") or raw.get("question") or "", "answer": answer,
        "baseline": raw.get("baseline") or (route if route in {"b1", "b2", "b3", "b4", "b5"} else "harness"),
        "provider": raw.get("provider") or "", "model": raw.get("model") or "",
        "route": route, "final_route": md.get("final_route") or ("harness_loop" if escalated else route),
        "escalated": escalated, "route_decision": rd,
        "citations": raw.get("citations") or tt.get("citations") or [],
        "tool_steps": int(tool_steps),
        "sql_error_count": int(tt.get("sql_error_count", md.get("sql_error_count", 0)) or 0),
        "sql_self_heal_count": int(tt.get("sql_self_heal_count", md.get("sql_self_heal_count", 0)) or 0),
        "conflict_detected": bool(md.get("conflict_detected") or (ver or {}).get("conflict_detected") or conflicts),
        "abstained": bool(md.get("abstained") if md.get("abstained") is not None else (
            (ver or {}).get("abstained", raw.get("is_unanswerable", is_unanswerable_text(answer))))),
        "abstention_reason": (ver or {}).get("abstention_reason"),
        "compression_count": len(comp),
        "compression_saved_tokens": sum(int(e.get("saved_tokens") or 0) for e in comp if isinstance(e, dict)),
        "citation_precision": md.get("citation_precision", (ver or {}).get("citation_precision")),
        "sentence_faithfulness": md.get("sentence_faithfulness", (ver or {}).get("sentence_faithfulness")),
        "total_latency_ms": float(tt.get("total_latency_ms", raw.get("latency_ms", 0.0)) or 0.0),
        "prompt_tokens": int(tt.get("prompt_tokens", raw.get("prompt_tokens", 0)) or 0),
        "completion_tokens": int(tt.get("completion_tokens", raw.get("completion_tokens", 0)) or 0),
        "cost_rmb": float(tt.get("cost_rmb", raw.get("cost_rmb", 0.0)) or 0.0),
        "steps": steps, "verified_facts": facts, "conflict_notes": conflicts,
        "compression_events": comp, "verification": ver, "evidence_map": _collect_evidence(steps, facts),
    }


def _scan_trace_files(trace_dirs: list[Path], session_path: Path) -> list[dict]:
    """扫描配置目录及会话日志，返回去重且防路径穿越的轨迹文件清单。"""
    cwd = Path.cwd().resolve()
    found, seen, used_ids = [], set(), set()

    def register(path: Path, root: Path | None):
        resolved = path.resolve()
        if resolved in seen or not resolved.is_file():
            return
        seen.add(resolved)
        count = sum(1 for line in resolved.read_text(encoding="utf-8").splitlines() if line.strip())
        if resolved.is_relative_to(cwd):
            label = resolved.relative_to(cwd).as_posix()
        elif root and resolved.is_relative_to(root.resolve()):
            label = f"{root.name}/{resolved.relative_to(root.resolve()).as_posix()}"
        else:
            label = resolved.name
        file_id = label
        suffix = 2
        while file_id in used_ids:
            file_id, suffix = f"{label}#{suffix}", suffix + 1
        used_ids.add(file_id)
        found.append({"file_id": file_id, "label": label, "path": str(resolved), "count": count})

    if session_path.exists():
        register(session_path, session_path.parent)
    for root in trace_dirs:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.jsonl")):
            if path.name in TRACE_FILENAMES or path.parent == root:
                register(path, root)
    return found


def create_ui_app(*, runner=None, trace_dirs=None, session_trace_path="traces/ui_sessions.jsonl") -> FastAPI:
    """构造 FastAPI 应用；支持纯轨迹回放与挂载 B5 runner 的多轮实时问答。"""
    app = FastAPI(title="Scholar-Harness-RAG 两级 Trace 可视化回放台")
    session_path = Path(session_trace_path)
    sessions: dict[str, AgentState] = {}

    def resolve_dirs() -> list[Path]:
        if trace_dirs is not None:
            return [Path(d) for d in trace_dirs]
        dirs = [Path("traces"), Path("eval/runs")]
        # 工作区 eval/runs 为空时，自动补充本机已归档的评测轨迹目录便于直接回放。
        if not (Path("eval/runs").exists() and any(Path("eval/runs").rglob("*.jsonl"))) and FALLBACK_RUNS_DIR.exists():
            dirs.append(FALLBACK_RUNS_DIR)
        return dirs

    def load_records(file_id: str) -> list[dict]:
        catalog = {item["file_id"]: item for item in _scan_trace_files(resolve_dirs(), session_path)}
        if file_id not in catalog:
            raise HTTPException(status_code=404, detail=f"未找到轨迹文件：{file_id}")
        return [json.loads(line) for line in Path(catalog[file_id]["path"]).read_text(encoding="utf-8").splitlines() if line.strip()]

    @app.get("/")
    def index():
        return FileResponse(STATIC_INDEX)

    @app.get("/api/health")
    def health():
        return {"status": "ok", "interactive_ready": runner is not None,
                "trace_files_count": len(_scan_trace_files(resolve_dirs(), session_path))}

    @app.get("/api/traces/files")
    def trace_files():
        return {"files": _scan_trace_files(resolve_dirs(), session_path)}

    @app.get("/api/traces/list")
    def trace_list(file_id: str = Query(...), route: str = Query(""), q: str = Query("")):
        items = [{k: norm[k] for k in SUMMARY_KEYS}
                 for idx, rec in enumerate(load_records(file_id))
                 for norm in (normalize_record(rec, idx),)]
        if route and route != "all":
            predicates = {"escalated": lambda x: x["escalated"], "conflict": lambda x: x["conflict_detected"],
                          "abstained": lambda x: x["abstained"]}
            pred = predicates.get(route, lambda x: x["route"] == route or x["final_route"] == route)
            items = [x for x in items if pred(x)]
        if q.strip():
            needle = q.strip().lower()
            items = [x for x in items if needle in f"{x['qid']} {x['question']} {x['answer']}".lower()]
        return {"file_id": file_id, "total": len(items), "items": items}

    @app.get("/api/traces/detail")
    def trace_detail(file_id: str = Query(...), index: int = Query(..., ge=0)):
        records = load_records(file_id)
        if index >= len(records):
            raise HTTPException(status_code=404, detail=f"轮次索引越界：{index}")
        return normalize_record(records[index], index)

    @app.post("/api/ask")
    def ask(req: AskRequest):
        if runner is None:
            raise HTTPException(
                status_code=503,
                detail="当前为纯轨迹回放模式，未挂载实时问答引擎。请使用 --provider local_vllm|deepseek_api|mock 启动服务。",
            )
        sid = (req.session_id or "default").strip() or "default"
        if req.reset_memory or sid not in sessions:
            sessions[sid] = AgentState(question=req.question)
        state = sessions[sid]
        prediction, trace = runner.run(req.question, state=state)
        TraceLogger(session_path).append(trace if isinstance(trace, TurnTrace) else TurnTrace.model_validate(trace))
        raw = prediction.model_dump(mode="json") if hasattr(prediction, "model_dump") else dict(prediction)
        detail = normalize_record(raw, index=max(0, len(state.turn_history) - 1))
        detail.update(session_id=sid, session_turns=len(state.turn_history))
        return detail

    return app


def _build_runner(args):
    """按需装配 B5FullScholarHarness；--provider none 时直接返回 None 避免加载模型。"""
    if args.provider == "none":
        return None
    from eval.m3_mock import m3_response
    from scholar_harness.baselines import B5FullScholarHarness
    from scholar_harness.llm import UnifiedLLMClient

    config = load_config(args.config)
    client = UnifiedLLMClient(args.provider, config=config,
                              mock_handler=m3_response if args.provider == "mock" else None)
    return B5FullScholarHarness.from_data(args.data_dir / args.dataset, client, dataset=args.dataset)


def main(argv=None):
    """命令行启动回放台服务；默认纯回放模式，按需挂载实时 B5 问答引擎。"""
    default_data = Path("data/processed") if Path("data/processed").exists() else FALLBACK_DATA_DIR
    parser = argparse.ArgumentParser(description="启动 Scholar-Harness-RAG 两级 Trace 可视化回放台")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--dataset", choices=["scholar_bench", "hybridqa", "qasper"], default="scholar_bench")
    parser.add_argument("--provider", choices=["none", "mock", "local_vllm", "deepseek_api"], default="none")
    parser.add_argument("--data-dir", type=Path, default=default_data)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--session-trace-path", default="traces/ui_sessions.jsonl")
    args = parser.parse_args(argv)

    import uvicorn

    uvicorn.run(create_ui_app(runner=_build_runner(args), session_trace_path=args.session_trace_path),
                host=args.host, port=args.port)


if __name__ == "__main__":
    main()
