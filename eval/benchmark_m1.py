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
                    "--max-budget-rmb", "5", "--output-dir", str(output_dir / f"{system}_{dataset}")]
            summary = run_baseline(args, encoder=encoder)
            baselines.append((dataset, system, summary))
    evidence = {"gpu": torch.cuda.get_device_name(0), "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "source_sha256": hashes, "index_build_or_load_s": builds,
                "ablations": ablations, "baselines": baselines, "total_cost_rmb": 0.0}
    (output_dir / "benchmark.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    lines = ["# Milestone 1 dev baseline and retrieval summary", "",
             f"Measured {evidence['timestamp_utc']} on {evidence['gpu']}. Total cloud spend: **0.0 RMB**.", "",
             "## Real GPU retrieval ablation", "",
             "BAAI/bge-m3 (fp16, max_length=1024) + SQLite FTS5/BM25 + RRF + "
             "BAAI/bge-reranker-v2-m3 (fp16, max_length=1024), cuda:0. "
             "Top-K=5, candidate_k=25; CRAG disabled in all modes to isolate ranking. "
             "Corpus: chunks.jsonl. Each mode receives one warm-up query; index/model loading is excluded. "
             "No paper/table oracle filters. Questions with no gold chunks or retrieval_eligible=false are excluded. "
             "Recall is mean fraction of gold evidence covered per question; Doc Recall counts the first five chunk hits' paper IDs.", "",
             "| Dataset | Mode | Eligible N | Chunk Recall@5 | Doc Recall@5 | P50 ms | P95 ms |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    lines += ["| " + " | ".join(str(v) if i < 3 else fmt(v) for i, v in enumerate(row)) + " |" for row in ablations]
    lines += ["", "## End-to-end offline pipeline verification", "",
              "**provider=mock (offline pipeline verification, 0.0 RMB).** These are deterministic "
              "span-selection/schema-aware SELECT probes, not learned-model QA quality estimates. "
              "No gold answers, gold SQL, question IDs or gold table IDs enter the mock responder. "
              "B1 executes real dense-only Top-5 retrieval over flattened_chunks.jsonl; B2 executes real "
              "read-only SQLite queries, auto lexical table selection (five HybridQA candidates), strict single-shot SQL. "
              "All generation calls use UnifiedLLMClient with disk cache and spend guard. "
              "Mock token counts use the client's conservative byte-based estimator, not a model tokenizer. "
              "QASPER B2 is N/A because QASPER has no SQLite database. "
              "Latency includes retrieval/schema selection, SQL, generation/cache and trace construction; excludes index loading. "
              "Live vLLM / DeepSeek off-peak evaluation is ready through --provider.", "",
              "| Dataset | System | N | EM | Token F1 | Chunk R@5 | Doc R@5 | SQL success | Abstention F1 / accuracy | P50 s | P95 s | Avg input / output tokens | RMB |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for dataset, system, s in baselines:
        lines.append(f"| {dataset} | {system} | {s['n']} | {fmt(s['exact_match'])} | {fmt(s['token_f1'])} | "
                     f"{fmt(s['recall_at_5'])} | {fmt(s['doc_recall_at_5'])} | {fmt(s['sql_exec_success_rate'])} | "
                     f"{fmt(s['abstention_f1'])} / {fmt(s['abstention_accuracy'])} | {fmt(s['latency_p50_s'])} | "
                     f"{fmt(s['latency_p95_s'])} | {fmt(s['avg_prompt_tokens'])} / {fmt(s['avg_completion_tokens'])} | {s['total_cost_rmb']:.1f} |")
    lines += ["", "## Reproduction and artifacts", "", "```sh",
              "bash scripts/bootstrap_venv.sh",
              f".venv/bin/python -m eval.benchmark_m1 --data-dir {data_dir} --output-dir {output_dir}",
              ".venv/bin/pytest -v", "```", "",
              "Repeated baseline runs resume from predictions.jsonl and preserve guard run accounting. "
              "Use a fresh output directory for fresh timing. Incremental retrieval traces are in retrieval.jsonl; "
              "benchmark.json records source SHA256 hashes and build/load timing. Each baseline directory contains "
              "run.json, predictions.jsonl, traces.jsonl, summary.json and summary.md. Artifacts, corpora and indexes remain gitignored. "
              "Ablation resume assumes unchanged data/models; choose a fresh directory after changing either.", ""]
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
