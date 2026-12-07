"""M2 零云费用复现：真实 GPU 检索/SQLite 与明确标注的本地规则生成对照。

运行：.venv/bin/python -m eval.benchmark_m2_smoke --output-dir eval/runs/m2_smoke
自动探测本机 8000 端口 vLLM；可显式 --provider mock 固定复现离线流程验证。
"""

import argparse
import hashlib
from datetime import UTC, datetime
from pathlib import Path

import httpx

from eval.checkpoint import load_predictions
from eval.m2_mock import m2_response
from eval.metrics import summarize
from eval.run_eval import default_data_dir, run_evaluation
from scholar_harness.baselines import B3FixedPipelineRAG, B4DynamicHarnessRAG
from scholar_harness.config import load_config
from scholar_harness.contracts import EvalQuestion
from scholar_harness.llm import LLMDiskCache, UnifiedLLMClient
from scholar_harness.retrieval import BGEM3Encoder, BGEReranker


def local_model():
    """只探测固定本机端点；连接不可用才回退 mock，不向云端发请求。"""
    try:
        response = httpx.get("http://127.0.0.1:8000/v1/models", timeout=2, trust_env=False)
        response.raise_for_status()
        models = response.json()["data"]
        return models[0]["id"] if models else None
    except (httpx.HTTPError, ValueError, KeyError):
        return None


def fmt(value):
    """无适用分母显示 N/A，避免把未执行 SQL 写成零成功率。"""
    return "N/A" if value is None else f"{value:.4f}"


def comparison_table(summaries):
    """固定列顺序，同时用于中文报告和协调者完成回报。"""
    fields = [("EM", "exact_match"), ("Token F1", "token_f1"), ("Recall@5", "recall_at_5"),
        ("SQL 执行成功率", "sql_exec_success_rate"), ("SQL 自愈率", "sql_self_heal_rate"),
        ("平均工具步数", "avg_tool_steps"), ("P50 延迟（秒）", "latency_p50_s"),
        ("P95 延迟（秒）", "latency_p95_s"), ("云费用（元）", "total_cost_rmb")]
    lines = ["| 指标 | B3 固定 7 阶段串行流水线 | B4 动态多源 Harness |", "| --- | ---: | ---: |"]
    lines.extend(f"| {label} | {fmt(summaries['b3'][key])} | {fmt(summaries['b4'][key])} |"
                 for label, key in fields)
    return "\n".join(lines)


def benchmark(data_dir, output_dir, report_path, *, provider="auto"):
    """同一开发集分别评测并续跑两套基线，另存一个跨论文多跳观测案例。"""
    import torch

    directory = Path(data_dir) / "scholar_bench"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    detected = local_model()
    if provider == "auto":
        provider = "local_vllm" if detected else "mock"
    if provider == "local_vllm" and not detected:
        raise RuntimeError("本机 8000 端口未发现 vLLM，请启动服务或使用 --provider mock")
    config = load_config("configs/default.yaml")
    # 统一预算覆盖长 Schema 与逐步目录；估算器按 UTF-8 字节保守记账。
    config.harness.max_question_tokens = 200000
    config.harness.compression_threshold_tokens = 1000000
    if detected:
        config.llm.providers["local_vllm"]["model"] = detected
        config.llm.providers["local_vllm"]["base_url"] = "http://127.0.0.1:8000/v1"
    # 缓存只属于本次实验，不修改其他项目的数据、模型或环境。
    client = UnifiedLLMClient(provider, config=config,
        cache=LLMDiskCache(output_dir / "responses.sqlite3"), mock_handler=m2_response)
    encoder = BGEM3Encoder(config.retrieval.embedding_model, device=config.retrieval.embedding_device)
    reranker = BGEReranker(config.retrieval.rerank_model, device=config.retrieval.rerank_device)
    questions = [EvalQuestion.model_validate_json(line) for line in
        (directory / "dev_smoke_20.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    hashes = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in
        ["dev_smoke_20.jsonl", "chunks.jsonl", "flattened_chunks.jsonl", "scholar_bench.sqlite"]}
    summaries, systems = {}, {}
    for name, baseline in [("b3", B3FixedPipelineRAG), ("b4", B4DynamicHarnessRAG)]:
        system = baseline.from_data(directory, client, encoder=encoder, reranker=reranker)
        systems[name] = system
        retrieval = system.retrieval if name == "b3" else system.toolbox.retrieval
        # 单独预热，不将首次模型加载/CUDA 初始化计入单题端到端延迟。
        retrieval.search_docs("retrieval method", top_k=1)
        manifest = {"system": name, "provider": provider, "model": client.model,
            "data_sha256": hashes, "responder_sha256": hashlib.sha256(
                Path("eval/m2_mock.py").read_bytes()).hexdigest(), "benchmark_version": 1,
            "embedding_model": encoder.model_name, "rerank_model": reranker.model_name,
            "harness": config.harness.model_dump(), "retrieval": config.retrieval.model_dump()}
        summaries[name] = run_evaluation(questions, system, output_dir / name, manifest=manifest)

    probe = EvalQuestion(qid="m2_cross_paper_probe", dataset="scholar_bench", split="diagnostic",
        question="Which two papers contribute the most metric cells? Then compare their methods using paper evidence.",
        gold_answers=[])
    # 额外案例不混入 20 题分数，保留跨表聚合→并发论文探索的完整轨迹。
    probe_answers = {}
    for name, system in systems.items():
        run_evaluation([probe], system, output_dir / f"{name}_probe", manifest={
            "system": name, "provider": provider, "model": client.model, "data_sha256": hashes,
            "responder_sha256": hashlib.sha256(Path("eval/m2_mock.py").read_bytes()).hexdigest()})
        probe_answers[name] = load_predictions(output_dir / f"{name}_probe" / "predictions.jsonl")[0]
    table = comparison_table(summaries)
    lines = ["# M2：B3 与 B4 零云费用冒烟对比", "",
        f"生成时间：{datetime.now(UTC).isoformat()}。", "",
        "## 实验边界", "",
        f"生成后端：`provider={provider}`，模型标识 `{client.model}`；8000 端口探测：{'可用' if detected else '不可用'}。",
        "本报告为离线流程与架构对照验证，0.0 RMB。规则生成结果不代表真实语言模型能力，也不作为正式优劣结论。"
            if provider == "mock" else "使用本机 vLLM 真实生成，云 API 支出为 0.0 RMB。",
        f"真实检索：`{torch.cuda.get_device_name(0)}`，BGE-M3 + FTS5/BM25 + RRF + BGE-Reranker-v2-m3 + CRAG。",
        "B3 使用拍平表格与正文的 flattened_chunks；B4 使用正文 chunks 和只读 scholar_bench.sqlite。所有 SQL 行来自真实 SQLite 执行。",
        "B3 的召回与精排实际运行在 GPU；B4 在 20 题中按 SQL/目录/窗口取证，不强制 GPU 检索，"
        "额外跨论文案例中的 search_docs 才实际执行 GPU 检索与精排。因此 B4 的低延迟包含规则直接定位章节的收益。",
        "同一确定性响应器处理两系统；只接收自然语言问题及可见证据，不接收 qid、金答案或 gold SQL。"
        "统计 SQL 模板和章节直查规则专为开发样本流程验证，不能外推到任意问题。",
        "跨源题注入一次不存在的 metric_score 列，再根据真实 SQLite 错误的 Schema 改为 metric_value；自愈率是受控故障注入结果。"
            if provider == "mock" else "SQL 自愈统计来自模型实际报错与修复。",
        "模型及索引加载后各预热一次；延迟包含规则/本地生成、检索、SQL、Harness 和缓存访问，不含模型加载。", "",
        "两系统使用相同生成后端；B4 工具步数上限 12，单题保守 Token 预算 200000，压缩水位 1000000。"
        "本组不主动触发压缩，压缩一致性由独立集成测试验证。", "",
        "## 开发集 20 题结果", "", table, "",
        "样本组成：12 道 SQL、4 道单篇方法直查、4 道跨表与正文联合题。下表按题型独立评分：", "",
        "| 题型 | 题数 | B3 EM / F1 | B4 EM / F1 |", "| --- | ---: | ---: | ---: |"]
    for kind, label in [("sql", "SQL 统计"), ("method_lookup", "单篇方法直查"), ("cross_source", "跨表与正文联合")]:
        subset = [q for q in questions if q.metadata["qa_kind"] == kind]
        scores = {name: summarize(subset, load_predictions(output_dir / name / "predictions.jsonl"))
                  for name in systems}
        lines.append(f"| {label} | {len(subset)} | {fmt(scores['b3']['exact_match'])} / {fmt(scores['b3']['token_f1'])} | "
                     f"{fmt(scores['b4']['exact_match'])} / {fmt(scores['b4']['token_f1'])} |")
    lines.extend(["", "B3 未调用结构化 SQL，SQL 指标为 N/A。B4 SQL 执行分母为实际调用 SQL 的题，"
        "自愈分母为 SQL 错误事件；平均步数按主代理工具调用统计，子代理调用详见子轨迹。",
        f"本次 B4 有 {summaries['b4']['sql_n']} 道 SQL 适用题，"
        f"{summaries['b4']['sql_error_count']} 次 SQL 错误、{summaries['b4']['sql_self_heal_count']} 次自愈。"
        "方法直查也通过 SQL 确定论文 ID，所以计入 SQL 适用题。",
        "Recall@5 仅统计含 gold_chunk_ids 的 8 题，使用实际暴露的完整块 ID；引用 ID 不参与 EM/F1。"
        "第 10 题 gold_answers 为三个独立结果行，现有评分器按备选答案取最高分；完整返回三行会被扣分，此限制同时适用于两系统。", "",
        "## Trace 观测案例", ""])
    for name in systems:
        prediction = probe_answers[name]
        trace = prediction.metadata["turn_trace"]
        tools = [s["tool_name"] or s.get("stage") for s in trace["steps"]
                 if s["kind"] in {"tool", "subagent"}]
        lines.extend([f"- {name.upper()} 额外跨论文案例：`{' → '.join(filter(None, tools))}`。",
                      f"  回答节选：{prediction.answer[:450]}"])
        for step in trace["steps"]:
            for subtrace in step["subagent_traces"]:
                subtools = [s["tool_name"] for s in subtrace["steps"] if s["kind"] == "tool"]
                lines.append(f"  子代理 {subtrace['paper_id']}：`{' → '.join(subtools)}`；证据 `{', '.join(subtrace['citations'])}`。")
    lines.extend(["", "B4 额外案例先对 papers 与 metrics_results 聚合选出两篇论文，再并发 explore_papers。"
        "子代理只访问各自论文，主消息只保留 findings/citations；完整正文与子步骤保存在 subagent_traces。",
        "压缩、重复调用熔断和 JSONL/CLI 往返另由 tests/test_m2_integration.py 验证；不把单测中的强制触发当作自然模型表现。", "",
        "SQL 自愈观测可在 `b4/traces.jsonl` 的跨源题中复查：`inspect_schema → query_sql（metric_score 报错）"
        "→ query_sql（Schema 确认 metric_value 后重写成功）→ list_paper_sections → read_doc_window`，"
        "成功 SQL 引用为 `[sql:q2]`，文档引用保留完整 `[doc:paper_id#chunk_id]`。"
            if provider == "mock" else "SQL 错误及重写前后对照保存在 `b4/traces.jsonl` 的 sql_error / sql_self_healed 字段。", "",
        "## 复现与原始证据", "", "```bash",
        "bash scripts/bootstrap_venv.sh", ".venv/bin/pip install -e '.[dev,retrieval,data,server]'",
        f".venv/bin/python -m eval.benchmark_m2_smoke --provider {provider} --data-dir {data_dir} --output-dir {output_dir}",
        ".venv/bin/pytest -v", "```", "",
        f"原始 predictions.jsonl、Turn/Step traces.jsonl、summary.json、run.json 与本地请求缓存保存在 `{output_dir}`。"
        "数据、索引、缓存和运行轨迹均不提交 Git；重新计时请使用新输出目录，原目录用于断点续跑。", "",
        "| 数据文件 | SHA256 |", "| --- | --- |"])
    lines.extend(f"| {name} | `{digest}` |" for name, digest in hashes.items())
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(table)
    return summaries


def main(argv=None):
    """仅提供 auto/mock/local_vllm 三种零云费用模式。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--output-dir", type=Path, default=Path("eval/runs/m2_smoke"))
    parser.add_argument("--report-path", type=Path, default=Path("eval/reports/m2_b3_vs_b4_smoke.md"))
    parser.add_argument("--provider", choices=["auto", "mock", "local_vllm"], default="auto")
    args = parser.parse_args(argv)
    return benchmark(args.data_dir, args.output_dir, args.report_path, provider=args.provider)


if __name__ == "__main__":
    main()
