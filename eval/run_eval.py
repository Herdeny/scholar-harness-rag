"""命令行基线评测：读取问题 JSONL，增量保存预测/轨迹，再输出 JSON 与 Markdown 汇总。

入口：python -m eval.run_eval；--help 可查看数据、系统与输出选项。
"""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from eval.checkpoint import append_jsonl, prediction_trace, prepare_run
from eval.metrics import markdown_summary, summarize
from eval.offline_mock import mock_response
from scholar_harness.baselines import (
    B1NaiveVectorRAG,
    B2PureTextToSQL,
    B3FixedPipelineRAG,
    B4DynamicHarnessRAG,
    B5FullScholarHarness,
)
from scholar_harness.config import load_config
from scholar_harness.contracts import EvalQuestion
from scholar_harness.db import ReadOnlySQLiteRunner
from scholar_harness.harness.state import AgentState
from scholar_harness.harness.trace import TurnTrace
from scholar_harness.llm import UnifiedLLMClient
from scholar_harness.retrieval import BGEM3Encoder, BGEReranker

DEV_SPLITS = {"hybridqa": "dev_tune", "qasper": "dev_30", "scholar_bench": "dev_smoke_20"}
BOUNDARY_SPLITS = {"scholar_bench_multi_turn": "multi_turn_32",
                   "scholar_bench_conflict": "conflict_30",
                   "scholar_bench_unanswerable": "unanswerable_40"}
ABLATIONS = {"router": "enable_router", "sentence_verifier": "enable_verifier",
             "memory_compression": "enable_compression", "subagents": "enable_subagent",
             "crag": "enable_crag"}


def default_data_dir():
    """优先使用工作区处理数据，否则使用本机已有的数据目录。"""
    local = Path("data/processed")
    return local if local.exists() else Path("/home/wzh/scholar-harness-rag/data/processed")


def attach_turn_trace(question, result):
    """把固定基线阶段适配到 Turn/Step 契约，保留原始阶段返回供回放。"""
    if "turn_trace" in result.metadata:
        return
    trace = TurnTrace(qid=result.qid, question=question.question,
        route="fixed_pipeline" if result.baseline == "b3" else result.baseline,
        answer=result.answer, citations=result.citations,
        tool_steps=result.metadata.get("tool_steps", 0), total_latency_ms=result.latency_ms,
        prompt_tokens=result.prompt_tokens, completion_tokens=result.completion_tokens,
        cost_rmb=result.cost_rmb, sql_error_count=result.metadata.get("sql_error_count", 0),
        sql_self_heal_count=result.metadata.get("sql_self_heal_count", 0))
    for item in result.metadata.get("trace", []):
        trace.add_step("llm" if item.get("tool") == "llm" else "tool",
            tool_name=item.get("tool"), stage=item.get("stage"),
            arguments=item.get("arguments", {}), result_summary=item,
            latency_ms=item.get("latency_ms", 0))
    result.metadata["turn_trace"] = trace.model_dump(mode="json")


def run_evaluation(questions, system, output_dir, *, manifest):
    """跳过已提交 qid，逐题运行并同步落盘；返回当前问题集合的汇总指标。"""
    predictions = prepare_run(output_dir, manifest)
    output_dir = Path(output_dir)
    done = {p.qid for p in predictions}
    if len({q.qid for q in questions}) != len(questions):
        raise ValueError("Question IDs must be unique")
    # 按已提交预测恢复各会话的账本；续跑不能跳过历史后把追问当作独立题。
    by_qid = {q.qid: q for q in questions}
    states = {}
    for pred in predictions:
        question = by_qid.get(pred.qid)
        sid = question.metadata.get("session_id") if question else None
        if sid and "agent_state" in pred.metadata:
            states[sid] = AgentState.model_validate(pred.metadata["agent_state"])
    with (output_dir / "predictions.jsonl").open("a", encoding="utf-8") as pred_file, (
            output_dir / "traces.jsonl").open("a", encoding="utf-8") as trace_file:
        for question in questions:
            # 以预测检查点中的 qid 为准，续跑不重复检索、生成或计费。
            if question.qid in done:
                continue
            sid = question.metadata.get("session_id")
            if sid and isinstance(system, B4DynamicHarnessRAG):
                state = states.setdefault(sid, AgentState(question=question.question))
                result = system.run(question, state=state)[0]
                result.metadata["agent_state"] = state.model_dump(mode="json")
            else:
                result = system.predict(question)
            attach_turn_trace(question, result)
            # 先写轨迹再提交预测；中途退出时可从预测内的轨迹副本恢复。
            append_jsonl(trace_file, prediction_trace(result))
            append_jsonl(pred_file, result.model_dump())
            predictions.append(result)
            done.add(result.qid)
            print(f"{result.qid}: committed ({len(done)} total)", flush=True)
    summary = summarize(questions, predictions)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(summary), encoding="utf-8")
    return summary


def parse_args(argv=None):
    """解析五条基线、边界集、核心消融、模型后端与输出目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=["b1", "b2", "b3", "b4", "b5"], required=True)
    parser.add_argument("--dataset", choices=[*DEV_SPLITS, *BOUNDARY_SPLITS], required=True)
    parser.add_argument("--split", help="JSONL filename stem; defaults to the dataset dev split")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--provider", choices=["local_vllm", "deepseek_api", "mock"], default="mock")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--table-scope", choices=["auto", "oracle_table"], default="auto")
    parser.add_argument("--syntax-retry", action="store_true", help="Non-strict B2: track one SQL error repair separately")
    parser.add_argument("--ablation", choices=list(ABLATIONS), action="append", default=[])
    for name in ["router", "verifier", "compression", "subagent", "crag"]:
        parser.add_argument(f"--no-{name}", action="store_true")
    return parser.parse_args(argv)


def main(argv=None, *, encoder=None, reranker=None):
    """创建带磁盘缓存及费用统计的基线，并用数据哈希约束续跑配置。"""
    args = parse_args(argv)
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    if args.system == "b2" and args.dataset == "qasper":
        raise ValueError("QASPER has no SQLite database; B2 is not applicable")
    toggles = {f"enable_{name}": not getattr(args, f"no_{name}") for name in
               ["router", "verifier", "compression", "subagent", "crag"]}
    toggles.update({ABLATIONS[name]: False for name in args.ablation})
    if args.system != "b5" and (args.ablation or not all(toggles.values())):
        raise ValueError("Ablation flags require --system b5")
    split = args.split or {**DEV_SPLITS, **BOUNDARY_SPLITS}[args.dataset]
    dataset = "scholar_bench" if args.dataset in BOUNDARY_SPLITS else args.dataset
    directory = args.data_dir / dataset
    source = directory / ("boundary" if args.dataset in BOUNDARY_SPLITS else "") / f"{split}.jsonl"
    questions = [EvalQuestion.model_validate_json(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    questions = questions[:args.limit]
    config = load_config(args.config)
    # B3/B4 mock 需要理解固定阶段和工具协议，仍只读取模型可见的输入。
    from eval.m2_mock import m2_response
    from eval.m3_mock import m3_response
    handler = m3_response if args.system == "b5" or args.dataset in BOUNDARY_SPLITS else (
        m2_response if args.system in {"b3", "b4"} else mock_response)
    client = UnifiedLLMClient(args.provider, config=config,
                              mock_handler=handler if args.provider == "mock" else None)
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output_dir or Path("eval/runs") / f"{run_id}_{args.system}_{args.dataset}"
    if args.system == "b1":
        encoder = encoder or BGEM3Encoder(config.retrieval.embedding_model, device=config.retrieval.embedding_device)
        system = B1NaiveVectorRAG.from_data(directory, client, encoder=encoder)
        corpus = directory / "flattened_chunks.jsonl"
    elif args.system == "b2":
        corpus = directory / f"{dataset}.sqlite"
        runner = ReadOnlySQLiteRunner(corpus, max_rows=config.harness.sql_max_rows,
                                      timeout_sec=config.harness.sql_timeout_sec)
        system = B2PureTextToSQL(runner, client, table_scope=args.table_scope,
                                 syntax_retry=args.syntax_retry)
    else:
        encoder = encoder or BGEM3Encoder(config.retrieval.embedding_model,
            device=config.retrieval.embedding_device)
        reranker = reranker or BGEReranker(config.retrieval.rerank_model,
            device=config.retrieval.rerank_device)
        baseline = {"b3": B3FixedPipelineRAG, "b4": B4DynamicHarnessRAG, "b5": B5FullScholarHarness}[args.system]
        system = baseline.from_data(directory, client, encoder=encoder, reranker=reranker,
                                    **(toggles if args.system == "b5" else {}))
        corpus = directory / ("flattened_chunks.jsonl" if args.system == "b3" else "chunks.jsonl")
    manifest = {"system": args.system, "dataset": args.dataset, "split": split,
                "provider": client.provider, "model": client.model,
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "corpus_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
                "table_scope": args.table_scope, "syntax_retry": args.syntax_retry,
                "ablations": args.ablation,
                "toggles": {name: getattr(args, f"no_{name}") for name in
                            ["router", "verifier", "compression", "subagent", "crag"]},
                "llm_temperature": config.llm.temperature, "embedding_model": config.retrieval.embedding_model,
                "rerank_model": config.retrieval.rerank_model,
                "retrieval_config": config.retrieval.model_dump(),
                "harness_config": config.harness.model_dump(),
                "sql_sha256": hashlib.sha256((directory / f"{dataset}.sqlite").read_bytes()).hexdigest()
                    if args.system in {"b4", "b5"} and (directory / f"{dataset}.sqlite").exists() else None,
                "mock_version": 3}
    summary = run_evaluation(questions, system, output, manifest=manifest)
    print(markdown_summary(summary))
    return summary


if __name__ == "__main__":
    main()
