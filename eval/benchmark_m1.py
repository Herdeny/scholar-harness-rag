"""运行 M1 本地 GPU 检索消融与零云费用的离线基线冒烟，输出测量记录与报告。

入口：.venv/bin/python -m eval.benchmark_m1 --output-dir eval/runs/m1_dev
基线复用 run_eval 命令行入口；报告明确区分真实检索与 mock 生成质量。
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from time import perf_counter

from eval.checkpoint import append_jsonl
from eval.metrics import mean, percentile, recall_at_k
from eval.run_eval import DEV_SPLITS, default_data_dir, main as run_baseline
from scholar_harness.contracts import EvalQuestion
from scholar_harness.retrieval import BGEM3Encoder, BGEReranker, HybridRetrievalService


MODES = ["dense_only", "bm25_only", "hybrid_no_rerank", "hybrid_rerank"]


def fmt(value):
    """统一报告中的小数格式，无适用样本显示 N/A。"""
    return "N/A" if value is None else f"{value:.4f}"


def benchmark(data_dir, output_dir, report_path):
    """读取三套开发集，续跑四种检索模式及适用的 B1/B2，生成 Markdown 报告。"""
    import torch

    output_dir.mkdir(parents=True, exist_ok=True)
    encoder, reranker = BGEM3Encoder(device="cuda:0"), BGEReranker(device="cuda:0")
    records, ablations, baselines, builds, hashes = [], [], [], [], {}
    raw_path = output_dir / "retrieval.jsonl"
    if raw_path.exists():
        records = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines()]
    completed = {(r["dataset"], r["mode"], r["qid"]) for r in records}
    for dataset, split in DEV_SPLITS.items():
        directory = data_dir / dataset
        source = directory / f"{split}.jsonl"
        questions = [EvalQuestion.model_validate_json(line) for line in source.read_text(encoding="utf-8").splitlines()]
        hashes[dataset] = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                           for name in [f"{split}.jsonl", "chunks.jsonl", "flattened_chunks.jsonl"]}
        # 没有 gold 块或明确不适用检索的题不计入消融分母。
        eligible = [q for q in questions if q.gold_chunk_ids and q.metadata.get("retrieval_eligible", True)]
        start = perf_counter()
        service = HybridRetrievalService(encoder, reranker).build_or_load(directory / "chunks.jsonl", directory / "index_chunks")
        builds.append((dataset, perf_counter() - start))
        for mode in MODES:
            # 每种模式先预热一次，计时不包含模型加载和首次 CUDA 内核启动。
            service.search_docs(eligible[0].question, mode=mode, enable_crag=False)
            with raw_path.open("a", encoding="utf-8") as handle:
                for q in eligible:
                    if (dataset, mode, q.qid) in completed:
                        continue
                    result = service.search_docs(q.question, top_k=5, candidate_k=25, mode=mode, enable_crag=False)
                    row = {"dataset": dataset, "mode": mode, "qid": q.qid,
                           "recall": recall_at_k([h.chunk_id for h in result.hits], q.gold_chunk_ids),
                           "doc_recall": recall_at_k([h.paper_id for h in result.hits], q.gold_doc_ids),
                           "latency_ms": result.total_latency_ms, "trace": result.model_dump()}
                    append_jsonl(handle, row)
                    records.append(row)
            rows = [r for r in records if r["dataset"] == dataset and r["mode"] == mode]
            ablations.append((dataset, mode, len(rows), mean([r["recall"] for r in rows]),
                              mean([r["doc_recall"] for r in rows if r["doc_recall"] is not None]),
                              percentile([r["latency_ms"] for r in rows], 50),
                              percentile([r["latency_ms"] for r in rows], 95)))
            print(f"Ablation {dataset} {mode}: {ablations[-1]}", flush=True)
        for system in (["b1"] if dataset == "qasper" else ["b1", "b2"]):
            args = ["--system", system, "--dataset", dataset, "--provider", "mock", "--data-dir", str(data_dir),
                    "--output-dir", str(output_dir / f"{system}_{dataset}")]
            summary = run_baseline(args, encoder=encoder)
            baselines.append((dataset, system, summary))
    evidence = {"gpu": torch.cuda.get_device_name(0), "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "source_sha256": hashes, "index_build_or_load_s": builds,
                "ablations": ablations, "baselines": baselines, "total_cost_rmb": 0.0}
    (output_dir / "benchmark.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    lines = ["# 里程碑 1：开发集基线与检索结果", "",
             f"测量时间：{evidence['timestamp_utc']}；设备：{evidence['gpu']}。云端总费用：**0.0 RMB**。", "",
             "## 真实 GPU 检索消融", "",
             "检索链为 BAAI/bge-m3（fp16，max_length=1024）+ SQLite FTS5/BM25 + RRF + "
             "BAAI/bge-reranker-v2-m3（fp16，max_length=1024），运行于 cuda:0。"
             "Top-K=5，candidate_k=25；所有模式均关闭 CRAG，以单独比较排序效果。"
             "语料为 chunks.jsonl。每种模式先预热一次，计时不含索引和模型加载。"
             "检索时不使用金标准论文或表格范围过滤；排除没有金标准块或 retrieval_eligible=false 的题目。"
             "块召回率取各题金标准证据覆盖比例的均值；文档召回率使用前五个命中块的论文 ID 计算。", "",
             "| 数据集 | 检索模式 | 适用题数 | 块召回率@5 | 文档召回率@5 | P50（毫秒） | P95（毫秒） |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    lines += ["| " + " | ".join(str(v) if i < 3 else fmt(v) for i, v in enumerate(row)) + " |" for row in ablations]
    lines += ["", "## 端到端离线流程验证", "",
              "**provider=mock（离线流程验证，0.0 RMB）。** mock 按确定规则选择文本片段或根据表结构生成 SELECT，"
              "这些分数用于验证流程，不能代表真实模型的问答质量。mock 不接收金标准答案、金标准 SQL、题目 ID 或金标准表 ID。"
              "B1 在 flattened_chunks.jsonl 上执行真实的纯稠密 Top-5 检索；B2 执行真实的只读 SQLite 查询，"
              "按词法匹配自动选表（HybridQA 取五张候选表），每题严格只尝试一次 SQL。"
              "生成统一经过 UnifiedLLMClient，保留磁盘缓存和费用统计。mock Token 数由客户端按字节保守估算，"
              "没有使用模型分词器。QASPER 没有 SQLite 数据库，因此 B2 不适用（N/A）。"
              "延迟包含检索或选表、SQL、生成或缓存读取及轨迹构建，不含索引加载。"
              "可通过 --provider 切换为真实 vLLM 或 DeepSeek 评测。", "",
              "| 数据集 | 系统 | 题数 | EM | Token F1 | 块召回率@5 | 文档召回率@5 | SQL 执行成功率 | 拒答 F1 / 准确率 | P50（秒） | P95（秒） | 平均输入 / 输出 Token | 费用（元） |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for dataset, system, s in baselines:
        lines.append(f"| {dataset} | {system} | {s['n']} | {fmt(s['exact_match'])} | {fmt(s['token_f1'])} | "
                     f"{fmt(s['recall_at_5'])} | {fmt(s['doc_recall_at_5'])} | {fmt(s['sql_exec_success_rate'])} | "
                     f"{fmt(s['abstention_f1'])} / {fmt(s['abstention_accuracy'])} | {fmt(s['latency_p50_s'])} | "
                     f"{fmt(s['latency_p95_s'])} | {fmt(s['avg_prompt_tokens'])} / {fmt(s['avg_completion_tokens'])} | {s['total_cost_rmb']:.1f} |")
    lines += ["", "## 复现命令与产物", "", "```sh",
              "bash scripts/bootstrap_venv.sh",
              f".venv/bin/python -m eval.benchmark_m1 --data-dir {data_dir} --output-dir {output_dir}",
              ".venv/bin/pytest -v", "```", "",
              "重复运行时从 predictions.jsonl 续跑，保留已记录的 Token 与费用；重新测时请使用新输出目录。"
              "retrieval.jsonl 保存增量检索轨迹；benchmark.json 保存源文件 SHA256 与索引构建/加载耗时。"
              "每个基线目录包含 run.json、predictions.jsonl、traces.jsonl、summary.json 和 summary.md。"
              "运行产物、语料和索引均由 Git 忽略。消融续跑要求数据和模型保持一致，变更后请使用新目录。", "",
              "## 结果解读", "",
              "以上是小规模开发集结果。检索表可用于比较召回与精排效果；SQL 执行成功率只表示语句可执行，"
              "不能据此认定答案语义正确。本次使用 mock 生成，云端费用为零，尚未测量真实生成模型的问答质量和云端实际计费。", ""]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--output-dir", type=Path, default=Path("eval/runs/m1_dev"))
    parser.add_argument("--report-path", type=Path, default=Path("eval/reports/m1_dev_baseline_summary.md"))
    args = parser.parse_args()
    benchmark(args.data_dir, args.output_dir, args.report_path)
