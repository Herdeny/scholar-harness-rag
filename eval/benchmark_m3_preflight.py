"""M3 零云费用预检：真实 GPU 检索、只读 SQLite、离线生成与可审计成本方案。

运行：.venv/bin/python -m eval.benchmark_m3_preflight
本入口固定使用 mock，不接受云端 provider；所有云费用仅通过 TokenPricing 计算。
"""

import argparse
import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from eval.benchmark_m2_smoke import local_model
from eval.checkpoint import load_predictions
from eval.m3_mock import m3_response
from eval.metrics import memory_compression_consistency, token_reduction_pct
from eval.run_eval import default_data_dir, run_evaluation
from scholar_harness.baselines import B4DynamicHarnessRAG, B5FullScholarHarness
from scholar_harness.config import load_config
from scholar_harness.contracts import EvalQuestion
from scholar_harness.llm import LLMDiskCache, UnifiedLLMClient
from scholar_harness.llm.pricing import TokenPricing
from scholar_harness.retrieval import BGEM3Encoder, BGEReranker

VARIANTS = {"b4": {}, "b5": {}, "b5_no_router": {"enable_router": False},
    "b5_no_verifier": {"enable_verifier": False}, "b5_no_compression": {"enable_compression": False},
    "b5_no_subagent": {"enable_subagent": False}, "b5_no_crag": {"enable_crag": False}}
SUBSETS = {"dev_smoke_20": "dev_smoke_20.jsonl", "multi_turn_32": "boundary/multi_turn_32.jsonl",
           "conflict_30": "boundary/conflict_30.jsonl", "unanswerable_40": "boundary/unanswerable_40.jsonl"}


def sha(path):
    """记录输入指纹，使报告、检查点和本机材料可以逐项核对。"""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cost_plan(config):
    """按明确的每题 Token 假设算期望值；不是尚未执行的真实模型实测费用。

    QASPER 无 SQL，B2 对该部分记为不适用。边界 102 条目实际为 198 轮/题，
    不能用 32 个会话误代 128 次生成，从而低估云费用。
    """
    pricing = TokenPricing(config.pricing)
    # 每条为（输入、输出）Token；所有 B4/B5 假设均在配置的单题额度内。
    assumptions = {"b1": (3000, 400), "b2": (4000, 300), "b3": (10000, 700),
        "b4": (12000, 800), "b5": (8000, 600), "b5_no_router": (12000, 800),
        "b5_no_verifier": (7500, 600), "b5_no_compression": (14000, 800),
        "b5_no_subagent": (8000, 600), "b5_no_crag": (9000, 600)}
    # 小试边界样本：2 个完整会话（8 轮）+ 5 冲突 + 5 拒答，共 18 次预测。
    scenarios = {"开发集小试": (50 + 30 + 20 + 18, 30, list(assumptions)[:5]),
                 "全量核心矩阵": (300 + 180 + 128 + 30 + 40, 180, list(assumptions))}
    rows = []
    for label, (n, no_sql_n, systems) in scenarios.items():
        prompt = completion = predictions = 0
        for system in systems:
            count = n - no_sql_n if system == "b2" else n
            predictions += count
            prompt += count * assumptions[system][0]
            completion += count * assumptions[system][1]
        costs = {str(ratio): pricing.estimate_cost("deepseek_api", "deepseek-chat", prompt,
                    completion, cache_hit_tokens=int(prompt * ratio)) for ratio in [0, 0.8, 1]}
        rows.append({"scenario": label, "predictions": predictions, "prompt_tokens": prompt,
                         "completion_tokens": completion, "costs_rmb": costs})
    return {"assumptions": assumptions, "scenarios": rows, "rates": config.pricing["deepseek-chat"],
            "local_vllm_rmb": pricing.estimate_cost("local_vllm", "Qwen/Qwen2.5-7B-Instruct", 1, 1)}


def fmt(value):
    """不适用显示 N/A，浮点数保留足够精度供协调者核对。"""
    return "N/A" if value is None else f"{value:.6f}" if isinstance(value, float) else str(value)


def tokens(predictions):
    """路由和压缩收益统一按输入加输出 Token 总量计算。"""
    return sum(p.prompt_tokens + p.completion_tokens for p in predictions)


def write_report(path, evidence):
    """中文报告同时列质量、效率、分母、压缩对照与费用假设。"""
    summaries, comparisons, plan = evidence["summaries"], evidence["comparisons"], evidence["cost_plan"]
    lines = ["# M3 B5 离线流程验证与云端费用方案", "", f"生成时间：{evidence['created_at']}。", "",
        "## 验证范围与可复现性", "",
        ("本次实际云 API 支出为 **0.0 RMB**。生成固定使用确定性离线 mock，未调用 DeepSeek；"
        "本报告验证集成、证据流、路由和指标统计，不能据此认定真实模型质量或正式基线优劣。"),
        (f"真实检索设备：**{evidence['gpu']}**；BGE-M3、FTS5/BM25、RRF、BGE-Reranker-v2-m3 实际执行。"
        f"本机 vLLM 探测：{evidence['local_vllm'] or '8000 端口不可用，本次未测真实本地生成'}。"),
        ("输入来自 Scholar-Bench 的只读副本；索引、请求缓存、预测和轨迹都位于忽略的运行目录。"
        "单测使用轻量检索替身；本表预检使用真实 GPU 权重，没有用替身替代检索模型。"),
        ("数据规模：开发集 20 题；多轮集 32 个会话 × 4 轮 = 128 轮；冲突集 30 题（20 正例、10 同分对照）；"
        "拒答集 40 题（30 不可回答、10 可回答对照），共 218 次预测/系统。"),
        ("离线响应器只接收问题文本、会话账本和工具观测，不接收 qid、gold 或元数据标签。"
        "多轮正文规则仅呈报 320 字符的证据摘要，用于验证指代与压缩保持率，未实现题目要求的完整长段逐字生成。"),
        ("冲突题的来源 A/B 在题面明确提供，通过 user_supplied 工具观测登记；controlled: 标签始终保留，"
        "它们是受控核对材料，不冒充底库检索结果。冲突指标也包括实验口径不同的数值差异，不等于证明同条件结论矛盾。"),
        (f"离线 Harness 单题 Token 额度：{evidence['harness']['max_question_tokens']}；"
        f"压缩水位线：{evidence['harness']['compression_threshold_tokens']}。这是覆盖长 Schema 的流程配置，"
        "不是云端成本估算配置。模型调用 Token 由 UTF-8 字节上界估算，不能代替真实服务返回的 tokenizer 用量。"),
        f"运行目录：`{evidence['output_dir']}`。", "", "复现命令：", "",
        "```bash", "bash scripts/bootstrap_venv.sh && .venv/bin/pytest -v",
        f".venv/bin/python -m eval.benchmark_m3_preflight --output-dir {evidence['output_dir']}", "```", "",
        "## 主要观察", "",
        (f"B5 开发集 EM 为 {fmt(summaries['b5']['dev_smoke_20']['exact_match'])}，"
         f"相对 B4 的 Token 降幅为 {fmt(comparisons['b5']['dev_smoke_20']['token_reduction_vs_b4_pct'])}%；"
         f"冲突检测 F1 为 {fmt(summaries['b5']['conflict_30']['conflict_detection_f1'])}，"
         f"拒答 F1 为 {fmt(summaries['b5']['unanswerable_40']['abstention_f1'])}。"
         "边界集上的 B5 Token 开销高于 B4，额外核验、补查和快通道失败升级并非总能省成本。"),
        (f"多轮压缩回答一致率为 {fmt(evidence['memory']['memory_compression_consistency'])}，"
         f"Token 降幅为 {fmt(evidence['memory']['token_reduction_pct'])}%。"
         "冲突题的 EM/Token F1 接近零：规则答案呈报原材料，与固定金答案句式不同，应使用专门冲突检测指标；"
         "不能把检测 F1 当作答案生成质量。"),
        ("四个规定子集的规则响应器没有主动调用 explore_papers，因此子代理消融的主表差异不能证明该模块收益。"
        "另加两次跨论文诊断，不混入主表：完整 B5 使用只读子代理，消融版顺序检索。"), "",
        "| 诊断系统 | 子代理数 | 主工具步数 | 拒答 | 云费用 RMB |", "| --- | ---: | ---: | --- | ---: |",
        *[f"| {name} | {probe['subagents']} | {probe['tool_steps']} | {'是' if probe['abstained'] else '否'} | {probe['cost_rmb']:.6f} |"
          for name, probe in evidence["probes"].items()], "",
        "## 质量与可靠性", "",
        ("引用准确率与句级忠实度是核验草稿审计值；关闭核验时为 N/A。拒答草稿没有事实句时沿用核验器的空断言约定值 1，"
        "因此不能只看引用均值评价可靠性。冲突指标只统计带 has_conflict 标签且启用核验的预测。"), "",
        "| 系统 | 子集 | n | EM | Token F1 | Recall@5 | 引用准确率 | 句级忠实度 | 拒答 F1 | 拒答准确率 | 冲突 P / R / F1（n） |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for system, subsets in summaries.items():
        for subset, s in subsets.items():
            values = [s[k] for k in ["n", "exact_match", "token_f1", "recall_at_5", "citation_precision",
                                    "sentence_faithfulness", "abstention_f1", "abstention_accuracy"]]
            conflict = " / ".join(fmt(s[k]) for k in ["conflict_detection_precision", "conflict_detection_recall", "conflict_detection_f1"])
            lines.append(f"| {system} | {subset} | " + " | ".join(fmt(v) for v in values) + f" | {conflict}（{s['conflict_n']}） |")
    lines += ["", "## 效率、路由与 SQL 自愈", "",
        ("延迟含本地磁盘缓存和热 GPU 状态，系统按固定顺序运行，未做随机交错或严格冷启动比较。"
        "快通道升级率以 fast_sql + fast_doc 为分母；入口 route 不改写，final_route 记录升级后的实际路径。"), "",
        "| 系统 | 子集 | 工具步数 | P50 / P95 秒 | 平均输入 / 输出 Token | SQL 成功率（n） | 自愈率（错误/修复） | SQL / Doc / Loop | 升级率 | 压缩次数 | 相对 B4 Token 降幅 % |",
        "| --- | --- | ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: |"]
    for system, subsets in summaries.items():
        for subset, s in subsets.items():
            routes = s["route_distribution"]
            lines.append(f"| {system} | {subset} | {fmt(s['avg_tool_steps'])} | {fmt(s['latency_p50_s'])} / {fmt(s['latency_p95_s'])} | "
                f"{fmt(s['avg_prompt_tokens'])} / {fmt(s['avg_completion_tokens'])} | {fmt(s['sql_exec_success_rate'])}（{s['sql_n']}） | "
                f"{fmt(s['sql_self_heal_rate'])}（{s['sql_error_count']}/{s['sql_self_heal_count']}） | "
                f"{routes['fast_sql']} / {routes['fast_doc']} / {routes['harness_loop']} | {fmt(s['escalation_rate'])} | "
                f"{s['compression_event_count']} | {fmt(comparisons[system][subset]['token_reduction_vs_b4_pct'])} |")
    lines += ["", "## 多轮压缩一致性", "",
        ("B5 未压缩与压缩运行按相同 qid 配对；EM 一致率和词项 F1 保持率比较两个预测，不是对金答案评分。"
        "缺失预测按零分计入，另报配对覆盖率；必须结合非零压缩事件和质量分数阅读，防止把共同拒答误当作保持成功。"), "",
        "| 比较轮数 | 配对覆盖率 | 回答一致率 | 词项 F1 保持率 | 压缩 Token 降幅 % |",
        "| ---: | ---: | ---: | ---: | ---: |",
        "| " + " | ".join(fmt(evidence["memory"][k]) for k in ["memory_compression_n", "memory_compression_coverage",
                "memory_compression_consistency", "memory_compression_f1_retention", "token_reduction_pct"]) + " |", "",
        "## 云 API 费用估算（仅方案，未执行）", "",
        ("以下为明确 Token 假设下的精确算术结果，**不是尚未运行的 DeepSeek 实测账单或保证上限**。"
        "费率来自 configs/default.yaml 的 2025-02-26 历史配置：每百万输入未命中 2 元、输入命中 0.5 元、输出 8 元。"
        "配置没有峰谷差价，因此峰时与谷时估算相同，不擅自套用过期折扣；付费前必须由协调者重新核价并向主人确认。"), "",
        "| 系统 | 假设每题输入 Token | 假设每题输出 Token |", "| --- | ---: | ---: |"]
    lines.extend(f"| {system} | {values[0]} | {values[1]} |" for system, values in plan["assumptions"].items())
    lines += ["", ("小试：HybridQA dev 50 + QASPER dev 30 + Scholar-Bench 20 + 边界 18 轮/题；B1~B5，"
        "B2 排除无 SQL 的 QASPER，共 560 次预测。全量：HybridQA 300 + QASPER 180 + 边界 198 轮/题；"
        "B1~B5 加 B5 五项核心消融，B2 同样排除 QASPER，共 6600 次预测。"
        "rerank 与 sparse_retrieval 的检索消融不包含在本次核心矩阵报价中；若追加，须另计费用。"), "",
        "| 方案 | 预测数 | 总输入 / 输出 Token | 峰时无缓存 RMB | 谷时无缓存 RMB | 峰时 80% 输入命中 RMB | 谷时 80% 输入命中 RMB | 100% 输入命中 RMB |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in plan["scenarios"]:
        costs = row["costs_rmb"]
        lines.append(f"| {row['scenario']} | {row['predictions']} | {row['prompt_tokens']} / {row['completion_tokens']} | "
            + " | ".join(f"{costs[str(ratio)]:.6f}" for ratio in [0, 0, 0.8, 0.8, 1]) + " |")
    lines += ["| RTX 4090 本地 Qwen2.5-7B-Instruct / vLLM | 同规模 | 按真实用量记录 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |", "",
        ("计算式：`(输入未命中×2 + 输入命中×0.5 + 输出×8) / 1,000,000`。80% 是云端前缀缓存假设；"
        "LLMDiskCache 完整请求命中时新增云费用为零，两种缓存不可混同。"),
        ("真实模型的步数、上下文和输出长度会变化；先做小试并根据服务返回 Token 重算全量。"
        "按配置 16000 Token 的单题额度全部计为较贵输出，6600 次预测的保守压力情景为 844.800000 元，超过项目 300 元红线；"
        "这不是 B1~B3 的硬上限，也不能据中心估计推断预算安全。已有累计项目支出未知，协调者须核对余额；"
        "建议确认小试费用后先执行小试，再按真实用量分批批准全量，保留缓存与断点，不新增代码级费用阻断器。"), "",
        "本地开源模型云 API 费用为 0.0 RMB，不含电费与机器折旧；本机端点本次不可用，尚欠真实本地生成对照。", "",
        "## 输入与实现指纹", "", "| 文件 | SHA-256 |", "| --- | --- |"]
    lines.extend(f"| {name} | `{digest}` |" for name, digest in evidence["sha256"].items())
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def benchmark(data_dir, output_dir, report_path):
    """复制本机材料并运行七套配置；每个系统/子集独立检查点，可安全续跑。"""
    import torch

    output = Path(output_dir)
    directory = output / "data/scholar_bench"
    source = Path(data_dir) / "scholar_bench"
    directory.mkdir(parents=True, exist_ok=True)
    names = ["chunks.jsonl", "scholar_bench.sqlite", *SUBSETS.values()]
    for name in names:
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(source / name, target)
        elif sha(target) != sha(source / name):
            raise ValueError("预检数据副本已变化，请选择新运行目录")
    if (source / "index_chunks").exists() and not (directory / "index_chunks").exists():
        shutil.copytree(source / "index_chunks", directory / "index_chunks")
    config = load_config("configs/default.yaml")
    plan = cost_plan(config)
    config.harness.max_question_tokens = 500000
    config.harness.compression_threshold_tokens = 1500
    client = UnifiedLLMClient("mock", config=config, mock_handler=m3_response,
                              cache=LLMDiskCache(output / "responses.sqlite3"))
    encoder = BGEM3Encoder(config.retrieval.embedding_model, device=config.retrieval.embedding_device)
    reranker = BGEReranker(config.retrieval.rerank_model, device=config.retrieval.rerank_device)
    hashes = {name: sha(directory / name) for name in names}
    hashes.update({name: sha(name) for name in ["eval/m3_mock.py", "eval/m2_mock.py",
        "eval/run_eval.py", "eval/metrics.py", "eval/benchmark_m3_preflight.py",
        "configs/default.yaml", "configs/eval_matrix.yaml", "src/scholar_harness/baselines/b5_full_harness.py",
        "src/scholar_harness/verifier/citation_verifier.py", "src/scholar_harness/harness/loop.py",
        "src/scholar_harness/harness/state.py", "src/scholar_harness/harness/router.py",
        "src/scholar_harness/tools/toolbox.py"]})
    summaries, predictions, systems = {}, {}, {}
    for name, options in VARIANTS.items():
        baseline = B4DynamicHarnessRAG if name == "b4" else B5FullScholarHarness
        system = baseline.from_data(directory, client, dataset="scholar_bench", encoder=encoder,
                                    reranker=reranker, **options)
        systems[name] = system
        if name == "b4":
            # 真实 GPU 预热不计入各题延迟；也确认本机模型权重可用。
            system.toolbox.retrieval.search_docs("retrieval method", top_k=1)
        summaries[name], predictions[name] = {}, {}
        for subset, filename in SUBSETS.items():
            questions = [EvalQuestion.model_validate_json(line) for line in
                         (directory / filename).read_text(encoding="utf-8").splitlines() if line.strip()]
            run_dir = output / name / subset
            summaries[name][subset] = run_evaluation(questions, system, run_dir, manifest={
                "system": name, "options": options, "provider": "mock", "sha256": hashes,
                "harness": config.harness.model_dump(), "retrieval": config.retrieval.model_dump()})
            predictions[name][subset] = load_predictions(run_dir / "predictions.jsonl")
    probes = {}
    probe = EvalQuestion(qid="m3_subagent_probe", dataset="scholar_bench", split="diagnostic",
        question="Which two papers contribute the most metric cells? Then compare their methods using paper evidence.",
        gold_answers=[])
    for name in ["b5", "b5_no_subagent"]:
        run_dir = output / "diagnostics" / name
        run_evaluation([probe], systems[name], run_dir, manifest={"system": name, "sha256": hashes,
            "provider": "mock", "harness": config.harness.model_dump()})
        prediction = load_predictions(run_dir / "predictions.jsonl")[0]
        probes[name] = {"subagents": sum(len(s["subagent_traces"]) for s in prediction.metadata["trace"]),
                       "tool_steps": prediction.metadata["tool_steps"], "abstained": prediction.is_unanswerable,
                       "cost_rmb": prediction.cost_rmb}
    comparisons = {name: {subset: {"token_reduction_vs_b4_pct": token_reduction_pct(
        tokens(predictions["b4"][subset]), tokens(rows))} for subset, rows in subsets.items()}
        for name, subsets in predictions.items()}
    memory = memory_compression_consistency(predictions["b5_no_compression"]["multi_turn_32"],
                                           predictions["b5"]["multi_turn_32"])
    memory["token_reduction_pct"] = token_reduction_pct(tokens(predictions["b5_no_compression"]["multi_turn_32"]),
                                                       tokens(predictions["b5"]["multi_turn_32"]))
    evidence = {"created_at": datetime.now(UTC).isoformat(), "gpu": torch.cuda.get_device_name(0),
        "local_vllm": local_model(), "output_dir": str(output), "sha256": hashes, "harness": config.harness.model_dump(),
        "summaries": summaries, "comparisons": comparisons, "memory": memory, "cost_plan": plan, "probes": probes}
    (output / "verification.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(report_path, evidence)
    return evidence


def main(argv=None):
    """预检入口固定零云费用；数据和报告路径均可指定。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--output-dir", type=Path, default=Path("eval/runs/m3_preflight"))
    parser.add_argument("--report", type=Path, default=Path("eval/reports/m3_b5_verification_and_cost_plan.md"))
    args = parser.parse_args(argv)
    result = benchmark(args.data_dir, args.output_dir, args.report)
    print(json.dumps({"memory": result["memory"], "cost_plan": result["cost_plan"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
