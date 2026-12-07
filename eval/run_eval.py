"""命令行基线评测：读取问题 JSONL，增量保存预测/轨迹，再输出 JSON 与 Markdown 汇总。

入口：python -m eval.run_eval；--help 可查看数据、系统与预算选项。
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from eval.checkpoint import append_jsonl, prepare_run
from eval.metrics import markdown_summary, summarize
from eval.offline_mock import mock_response
from scholar_harness.baselines import B1NaiveVectorRAG, B2PureTextToSQL
from scholar_harness.config import load_config
from scholar_harness.contracts import EvalQuestion
from scholar_harness.db import ReadOnlySQLiteRunner
from scholar_harness.llm import UnifiedLLMClient
from scholar_harness.retrieval import BGEM3Encoder


DEV_SPLITS = {"hybridqa": "dev_tune", "qasper": "dev_30", "scholar_bench": "dev_smoke_20"}


def default_data_dir():
    """优先使用工作区处理数据，否则使用本机已有的数据目录。"""
    local = Path("data/processed")
    return local if local.exists() else Path("/home/wzh/scholar-harness-rag/data/processed")


def run_evaluation(questions, system, output_dir, *, manifest):
    """跳过已提交 qid，逐题运行并同步落盘；返回当前问题集合的汇总指标。"""
    predictions = prepare_run(output_dir, manifest, system.client)
    output_dir = Path(output_dir)
    done = {p.qid for p in predictions}
    if len({q.qid for q in questions}) != len(questions):
        raise ValueError("Question IDs must be unique")
    with (output_dir / "predictions.jsonl").open("a", encoding="utf-8") as pred_file, (
            output_dir / "traces.jsonl").open("a", encoding="utf-8") as trace_file:
        for question in questions:
            # 以预测检查点中的 qid 为准，续跑不重复检索、生成或计费。
            if question.qid in done:
                continue
            result = system.predict(question)
            # 先写轨迹再提交预测；中途退出时可从预测内的轨迹副本恢复。
            append_jsonl(trace_file, {"qid": result.qid, "steps": result.metadata.get("trace", [])})
            append_jsonl(pred_file, result.model_dump())
            predictions.append(result)
            done.add(result.qid)
            print(f"{result.qid}: committed ({len(done)} total)", flush=True)
    summary = summarize(questions, predictions)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(summary), encoding="utf-8")
    return summary


def parse_args(argv=None):
    """解析 B1/B2、开发集切分、模型后端、预算和输出目录参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=["b1", "b2"], required=True)
    parser.add_argument("--dataset", choices=list(DEV_SPLITS), required=True)
    parser.add_argument("--split", help="JSONL filename stem; defaults to the dataset dev split")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--provider", choices=["local_vllm", "deepseek_api", "mock"], default="mock")
    parser.add_argument("--allow-peak", action="store_true", help="Allow only guard-capped small peak smoke requests")
    parser.add_argument("--max-budget-rmb", type=float, default=5.0)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--table-scope", choices=["auto", "oracle_table"], default="auto")
    parser.add_argument("--syntax-retry", action="store_true", help="Non-strict B2: track one SQL error repair separately")
    return parser.parse_args(argv)


def main(argv=None, *, encoder=None):
    """创建受缓存与预算护栏保护的基线，并用数据哈希约束续跑配置。"""
    args = parse_args(argv)
    if not 0 < args.max_budget_rmb <= 5:
        raise ValueError("M1 smoke budget must be greater than 0 and at most 5 RMB")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    if args.system == "b2" and args.dataset == "qasper":
        raise ValueError("QASPER has no SQLite database; B2 is not applicable")
    split = args.split or DEV_SPLITS[args.dataset]
    directory = args.data_dir / args.dataset
    source = directory / f"{split}.jsonl"
    questions = [EvalQuestion.model_validate_json(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    questions = questions[:args.limit]
    config = load_config(args.config)
    # M1 开发冒烟每次最多 5 RMB；峰时还要遵守更小的请求数与金额上限。
    config.budget.per_run_budget_rmb = min(config.budget.per_run_budget_rmb, args.max_budget_rmb)
    config.budget.peak_smoke_budget_rmb = min(config.budget.peak_smoke_budget_rmb, args.max_budget_rmb)
    client = UnifiedLLMClient(args.provider, config=config,
                              mock_handler=mock_response if args.provider == "mock" else None)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output_dir or Path("eval/runs") / f"{run_id}_{args.system}_{args.dataset}"
    if args.system == "b1":
        encoder = encoder or BGEM3Encoder(config.retrieval.embedding_model, device=config.retrieval.embedding_device)
        system = B1NaiveVectorRAG.from_data(directory, client, encoder=encoder, allow_peak=args.allow_peak)
        corpus = directory / "flattened_chunks.jsonl"
    else:
        corpus = directory / f"{args.dataset}.sqlite"
        runner = ReadOnlySQLiteRunner(corpus, max_rows=config.harness.sql_max_rows,
                                      timeout_sec=config.harness.sql_timeout_sec)
        system = B2PureTextToSQL(runner, client, table_scope=args.table_scope,
                                 syntax_retry=args.syntax_retry, allow_peak=args.allow_peak)
    manifest = {"system": args.system, "dataset": args.dataset, "split": split,
                "provider": client.provider, "model": client.model,
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "corpus_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
                "table_scope": args.table_scope, "syntax_retry": args.syntax_retry,
                "llm_temperature": config.llm.temperature, "embedding_model": config.retrieval.embedding_model,
                "ledger_path": str(Path(config.llm.ledger_path).resolve()), "mock_version": 1}
    summary = run_evaluation(questions, system, output, manifest=manifest)
    print(markdown_summary(summary))
    return summary


if __name__ == "__main__":
    main()
