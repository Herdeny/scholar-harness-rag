"""试跑的确定性切片和中文报告；不下载模型，也不调用任何模型端点。"""

from pathlib import Path

SLICES = {"hybridqa": ("dev_tune", 50), "qasper": ("dev_30", 30),
          "scholar_bench": ("dev_smoke_20", 20),
          "scholar_bench_multi_turn": ("multi_turn_32", 12),
          "scholar_bench_conflict": ("conflict_30", 10),
          "scholar_bench_unanswerable": ("unanswerable_40", 10)}
PROVIDERS = {"deepseek_api": "DeepSeek API", "local_vllm": "本地 RTX 4090 Qwen2.5-7B-Instruct",
             "mock": "离线模拟（mock，不代表真实模型）"}


def select_pilot_questions(questions, dataset, limit=None):
    """开发集取前 N 题；边界集固定 7:3；多轮按首次出现的会话顺序取整组。"""
    if dataset.endswith("multi_turn"):
        sessions = {}
        for question in questions:
            sessions.setdefault(question.metadata["session_id"], []).append(question)
        # --limit 对多轮表示会话数，其余子集表示题数，避免切断指代链。
        selected = list(sessions.values())[:min(3, limit) if limit else 3]
        return [q for turns in selected for q in sorted(turns, key=lambda q: q.metadata["turn_index"])]
    size = min(SLICES[dataset][1], limit) if limit else SLICES[dataset][1]
    if dataset.endswith(("conflict", "unanswerable")):
        flag = (lambda q: q.metadata["has_conflict"]) if dataset.endswith("conflict") else (
            lambda q: q.is_unanswerable)
        positive = round(size * 0.7)
        yes = [q for q in questions if flag(q)][:positive]
        no = [q for q in questions if not flag(q)][:size - positive]
        if len(yes) + len(no) != size:
            raise ValueError("边界切片缺少足够的正例或负例，无法保持指定比例")
        chosen = {q.qid for q in yes + no}
        return [q for q in questions if q.qid in chosen]
    return questions[:size]


def write_report(path, summaries, *, retrieval_device="cuda:0"):
    """每个子集并排展示两后端；缺失结果明确标为未运行，绝不填入模拟分数。"""
    providers = ["deepseek_api", "local_vllm"] + (["mock"] if "mock" in summaries else [])
    status = ("当前状态：尚未运行真实评测，以下为待填写的对照模板。" if not summaries else
              "当前状态：按检查点汇总已完成项；未运行项保留空缺。")
    rows = ["# M3 真实双后端开发试跑", "", status, "开发切片用于调参与联调，不作为最终测试成绩。",
            "默认规模：HybridQA 50 题、QASPER 30 题、Scholar-Bench 20 题；",
            "边界集为前 3 个完整会话（12 轮）、冲突 7 正 3 负、拒答 7 不可答 3 可答。",
            "默认每个后端共 630 题次；QASPER 跳过 B2。",
            f"检索设备：`{retrieval_device}`。Token 保留缓存响应的原始用量；费用为检查点累计新增费用。",
            "费率取自配置文件，云端运行前需人工确认费率与费用估算。", ""]
    for dataset, (split, _) in SLICES.items():
        rows += [f"## {dataset} / {split}", "",
                 "| 基线 | 后端 | 题数 | EM | F1 | 引用精度 | 冲突 F1 | 拒答 F1 | P50/P95 秒 | 输入/输出 Token | 费用（元） |",
                 "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |"]
        for system in ["b1", "b2", "b3", "b4", "b5"]:
            for provider in providers:
                summary = summaries.get(provider, {}).get(system, {}).get(dataset)
                if system == "b2" and dataset == "qasper":
                    rows.append(f"| B2 | {PROVIDERS[provider]} | 不适用（无 SQL 库） | — | — | — | — | — | — | — | — |")
                elif summary is None:
                    rows.append(f"| {system.upper()} | {PROVIDERS[provider]} | 未运行 | — | — | — | — | — | — | — | — |")
                else:
                    def fmt(key):
                        value = summary.get(key)
                        return "—" if value is None else f"{value:.3f}"
                    n = summary["n"]
                    prompt = round(summary.get("avg_prompt_tokens", 0) * n)
                    completion = round(summary.get("avg_completion_tokens", 0) * n)
                    rows.append(f"| {system.upper()} | {PROVIDERS[provider]} | {n} | {fmt('exact_match')} | "
                        f"{fmt('token_f1')} | {fmt('citation_precision')} | {fmt('conflict_detection_f1')} | "
                        f"{fmt('abstention_f1')} | {fmt('latency_p50_s')}/{fmt('latency_p95_s')} | "
                        f"{prompt}/{completion} | {summary.get('total_cost_rmb', 0):.6f} |")
        rows.append("")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows).rstrip() + "\n", encoding="utf-8")
