"""Plan A 开发试跑：共享本地检索模型，串行或双线程比较本地 Qwen 与 DeepSeek。"""

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# 同时支持 python -m eval.run_real_pilot 和直接运行脚本，均从仓库根目录导入评测模块。
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.real_pilot_support import SLICES, select_pilot_questions, write_report
from eval.run_eval import default_data_dir, main as run_eval
from scholar_harness.config import load_config
from scholar_harness.retrieval import BGEM3Encoder, BGEReranker


class LockedRetrievalModel:
    """编码器/精排器共享一把锁，连首次加载也串行执行，避免重复占用显存。"""

    def __init__(self, model, lock):
        self.model, self.lock = model, lock
        self.cache_key = getattr(model, "cache_key", type(model).__name__)

    def encode(self, texts):
        with self.lock:
            return self.model.encode(texts)

    def score(self, query, texts):
        with self.lock:
            return self.model.score(query, texts)


def main(argv=None, *, encoder=None, reranker=None):
    """直接复用 run_eval 的检查点和 LLMDiskCache；默认仅运行本地后端。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--providers", nargs="+", choices=["local_vllm", "deepseek_api", "mock"],
                        default=["local_vllm"])
    parser.add_argument("--parallel", action="store_true", help="两个后端并行；共享检索模型串行访问")
    parser.add_argument("--retrieval-device", default="cuda:0", help="cuda:0（默认）或 cpu")
    parser.add_argument("--limit", type=int, help="各普通子集题数上限；多轮集为完整会话数上限（最多 3 组）")
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("eval/runs/m3_real_pilot"))
    parser.add_argument("--report", type=Path, default=Path("eval/reports/m3_real_pilot_report.md"))
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须大于零")
    config = load_config(args.config)
    lock, setup_lock, report_lock = threading.Lock(), threading.Lock(), threading.Lock()
    encoder = LockedRetrievalModel(encoder if encoder is not None else BGEM3Encoder(
        config.retrieval.embedding_model, device=args.retrieval_device), lock)
    reranker = LockedRetrievalModel(reranker if reranker is not None else BGEReranker(
        config.retrieval.rerank_model, device=args.retrieval_device), lock)
    # 所有输入先检查，避免运行中途才发现缺少边界集，尤其避免无效云端支出。
    for dataset, (split, _) in SLICES.items():
        boundary = dataset.startswith("scholar_bench_")
        directory = args.data_dir / ("scholar_bench" if boundary else dataset)
        source = directory / ("boundary" if boundary else "") / f"{split}.jsonl"
        if not source.is_file():
            raise FileNotFoundError(source)
    providers = list(dict.fromkeys(args.providers))
    summaries = {provider: {} for provider in providers}

    def run_provider(provider):
        """各后端独立运行目录；每完成一格刷新报告，失败仍保留已完成的证据。"""
        prompt = completion = 0
        cost = 0.0
        print(f"[{provider}] 开始评测或续跑，共 29 个基线/数据集评测项", flush=True)
        for system in ["b1", "b2", "b3", "b4", "b5"]:
            print(f"[{provider} | {system}] 切换基线", flush=True)
            for dataset, (split, _) in SLICES.items():
                if system == "b2" and dataset == "qasper":
                    continue
                output = args.output_dir / provider / system / dataset
                print(f"[{provider} | {system} | {dataset}] 开始数据集，切片={split}，检查点={output}", flush=True)
                summary = run_eval(["--system", system, "--dataset", dataset, "--split", split,
                    "--provider", provider, "--data-dir", str(args.data_dir), "--config", str(args.config),
                    "--output-dir", str(output)], encoder=encoder, reranker=reranker,
                    question_selector=lambda questions: select_pilot_questions(questions, dataset, args.limit),
                    retrieval_device=args.retrieval_device, setup_lock=setup_lock,
                    prior_usage={"prompt_tokens": prompt, "completion_tokens": completion, "cost_rmb": cost},
                    print_summary=False)
                with report_lock:
                    summaries[provider].setdefault(system, {})[dataset] = summary
                    completed = [item for datasets in summaries[provider].values() for item in datasets.values()]
                    prompt = round(sum(item.get("avg_prompt_tokens", 0) * item["n"] for item in completed))
                    completion = round(sum(item.get("avg_completion_tokens", 0) * item["n"] for item in completed))
                    cost = sum(item.get("total_cost_rmb", 0) for item in completed)
                    print(f"[{provider} | {system} | {dataset}，评测项 {len(completed)}/29] "
                          f"已完成 {summary['n']} 题（含检查点），累计输入/输出 Token={prompt}/{completion}，"
                          f"累计费用={cost:.6f} RMB", flush=True)
                    write_report(args.report, summaries, retrieval_device=args.retrieval_device)
                    args.output_dir.mkdir(parents=True, exist_ok=True)
                    (args.output_dir / "comparison.json").write_text(
                        json.dumps(summaries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.parallel:
        with ThreadPoolExecutor(max_workers=len(providers)) as pool:
            list(pool.map(run_provider, providers))
    else:
        for provider in providers:
            run_provider(provider)
    print(f"全部评测完成：后端={','.join(providers)}，评测项={29 * len(providers)}；"
          f"报告={args.report.resolve()}；检查点={args.output_dir.resolve()}", flush=True)
    return summaries


if __name__ == "__main__":
    main()
