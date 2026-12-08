"""输入标准问题与预测，计算答案、检索、SQL、拒答、耗时及成本指标。

得分范围为 0..1；无适用样本的指标返回 None。纯数值答案允许 1e-4 相对误差
或 1e-6 绝对误差；保留百分号单位，避免把 50%、50 和 0.5 混为一谈。
"""

import math
import re
import string
from collections import Counter

from scholar_harness.answers import is_unanswerable_text

NUMBER = r"([+-]?(?:\d[\d,]*(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)\s*(%)?"


def strip_citations(text):
    """移除文档或 SQL 引用标签，避免引用 ID 影响答案评分。"""
    return re.sub(r"\[(?:doc|sql|controlled):[^\]]+\]", "", text).strip()


def normalize_answer(text):
    """按 SQuAD 规则小写化，移除标点、英文冠词并合并空白。"""
    text = strip_citations(text).lower()
    text = "".join(c for c in text if c not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def numeric_match(answer, gold, rel_tol=1e-4, abs_tol=1e-6):
    """仅对完整数值答案做容差比较，支持千分位、科学计数法及百分号。"""
    left = re.fullmatch(NUMBER, strip_citations(answer).lower())
    right = re.fullmatch(NUMBER, strip_citations(gold).lower())
    return bool(left and right and left[2] == right[2] and math.isclose(
        float(left[1].replace(",", "")), float(right[1].replace(",", "")),
        rel_tol=rel_tol, abs_tol=abs_tol))


def exact_match(answer, gold):
    """纯数值先做容差匹配，其余答案比较归一化文本。"""
    # 先比较数值，防止删标点后将 -1 与 1、1.0 与 10 误判为相同。
    if all(re.fullmatch(NUMBER, strip_citations(t).lower()) for t in (answer, gold)):
        return float(numeric_match(answer, gold))
    return float(normalize_answer(answer) == normalize_answer(gold))


def token_f1(answer, gold):
    """计算词项多重集的 F1；纯数值保持与 EM 相同的符号、单位及容差语义。"""
    if all(re.fullmatch(NUMBER, strip_citations(t).lower()) for t in (answer, gold)):
        return float(numeric_match(answer, gold))
    if exact_match(answer, gold):
        return 1.0
    left, right = normalize_answer(answer).split(), normalize_answer(gold).split()
    overlap = sum((Counter(left) & Counter(right)).values())
    return 2 * overlap / (len(left) + len(right)) if overlap else 0.0


def recall_at_k(retrieved, gold, k=5):
    """前 K 个命中覆盖的不同金标准证据占比；无金标准时返回 None。"""
    return len(set(retrieved[:k]) & set(gold)) / len(set(gold)) if gold else None


def percentile(values, percent):
    """排序后线性插值计算分位数；用于 P50/P95，空样本返回 None。"""
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * percent / 100
    lo, hi = math.floor(index), math.ceil(index)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def abstention_scores(gold_flags, predicted_flags):
    """以不可回答为正类计算拒答 F1，同时计算所有样本的拒答分类准确率。"""
    tp = sum(g and p for g, p in zip(gold_flags, predicted_flags))
    fp = sum(not g and p for g, p in zip(gold_flags, predicted_flags))
    fn = sum(g and not p for g, p in zip(gold_flags, predicted_flags))
    denom = 2 * tp + fp + fn
    return {"abstention_f1": 2 * tp / denom if denom else 0.0,
            "abstention_accuracy": sum(g == p for g, p in zip(gold_flags, predicted_flags)) / len(gold_flags)
            if gold_flags else None}


def mean(values):
    """计算适用样本的均值，空分母用 None 表示不适用。"""
    return sum(values) / len(values) if values else None


def citation_precision(predictions):
    """仅平均实际经过核验的草稿审计值；关闭 verifier 的预测不参与分母。"""
    return mean([p.metadata["citation_precision"] for p in predictions
                 if p.metadata.get("citation_precision") is not None])


def sentence_faithfulness(predictions):
    """句级支持率按核验预测求均值，保留删改前草稿的审计语义。"""
    return mean([p.metadata["sentence_faithfulness"] for p in predictions
                 if p.metadata.get("sentence_faithfulness") is not None])


def conflict_detection_f1(questions, predictions):
    """仅使用显式标注 has_conflict 且经过核验的样本，正负对照均计入。"""
    by_qid = {q.qid: q for q in questions}
    pairs = [(bool(by_qid[p.qid].metadata["has_conflict"]), bool(p.metadata["conflict_detected"]))
             for p in predictions if p.qid in by_qid and "has_conflict" in by_qid[p.qid].metadata
             and p.metadata.get("conflict_detected") is not None]
    tp = sum(g and p for g, p in pairs)
    fp = sum(not g and p for g, p in pairs)
    fn = sum(g and not p for g, p in pairs)
    return {"conflict_n": len(pairs),
            "conflict_detection_precision": tp / (tp + fp) if tp + fp else (0.0 if pairs else None),
            "conflict_detection_recall": tp / (tp + fn) if tp + fn else (0.0 if pairs else None),
            "conflict_detection_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else (0.0 if pairs else None)}


def memory_compression_consistency(uncompressed_preds, compressed_preds):
    """按 qid 配对同一会话的回答；报告 EM 一致率与词项 F1 保持率。

    这是压缩前后答案的保留程度，不是对金答案的质量分数。缺失预测按零分计入，
    并单列配对覆盖率，避免只比较容易成功的交集而掩盖遗漏。
    """
    left, right = ({p.qid: p for p in rows} for rows in (uncompressed_preds, compressed_preds))
    ids, paired = set(left) | set(right), set(left) & set(right)
    return {"memory_compression_n": len(ids), "memory_compression_paired_n": len(paired),
            "memory_compression_coverage": len(paired) / len(ids) if ids else None,
            "memory_compression_consistency": sum(exact_match(left[q].answer, right[q].answer) for q in paired) / len(ids) if ids else None,
            "memory_compression_f1_retention": sum(token_f1(left[q].answer, right[q].answer) for q in paired) / len(ids) if ids else None}


def token_reduction_pct(baseline_tokens, target_tokens):
    """总输入加输出 Token 相对 B4/未压缩运行的降幅；负数表示开销增加。"""
    return 100 * (baseline_tokens - target_tokens) / baseline_tokens if baseline_tokens else None


def route_distribution(predictions):
    """入口路由计数与快通道升级率；另列总样本升级率，避免混淆分母。"""
    valid = {"fast_sql", "fast_doc", "harness_loop"}
    route_rows = [(p, p.metadata.get("route") or p.metadata.get("turn_trace", {}).get("route"))
                  for p in predictions]
    routes = Counter(route for _, route in route_rows if route in valid)
    fast_n = routes["fast_sql"] + routes["fast_doc"]
    escalated = sum(bool(p.metadata.get("escalated")) for p, route in route_rows if route in valid)
    return {"route_distribution": {name: routes[name] for name in ["fast_sql", "fast_doc", "harness_loop"]},
            "route_n": sum(routes.values()), "escalated_n": escalated,
            "escalation_rate": escalated / fast_n if fast_n else None,
            "overall_escalation_rate": escalated / sum(routes.values()) if routes else None}


def summarize(questions, predictions):
    """按 qid 对齐预测；答案对多个 gold 取最高分，各指标使用独立适用分母。"""
    by_qid = {q.qid: q for q in questions}
    pairs = [(by_qid[p.qid], p) for p in predictions if p.qid in by_qid]
    em, f1, chunk_recall, doc_recall, sql, first_sql = [], [], [], [], [], []
    gold_flags, predicted_flags = [], []
    for q, p in pairs:
        golds = ["UNANSWERABLE"] if q.is_unanswerable else q.gold_answers
        abstained = is_unanswerable_text(p.answer)
        em.append(1.0 if q.is_unanswerable and abstained else
                  max((exact_match(p.answer, g) for g in golds), default=0.0))
        f1.append(1.0 if q.is_unanswerable and abstained else
                  max((token_f1(p.answer, g) for g in golds), default=0.0))
        # 排除纯 SQL 系统及 retrieval_eligible=false 的题，避免扭曲 Recall@5。
        if p.baseline != "b2" and q.metadata.get("retrieval_eligible", True):
            if q.gold_chunk_ids:
                chunk_recall.append(recall_at_k(p.retrieved_chunk_ids, q.gold_chunk_ids))
            if q.gold_doc_ids:
                doc_recall.append(recall_at_k(p.retrieved_doc_ids, q.gold_doc_ids))
        if (q.dataset == "hybridqa" or q.dataset.startswith("scholar_bench")) and "sql_exec_ok" in p.metadata:
            sql.append(float(p.metadata["sql_exec_ok"]))
            first_sql.append(float(p.metadata["sql_first_pass_ok"]))
        gold_flags.append(q.is_unanswerable)
        predicted_flags.append(p.is_unanswerable or abstained)
    rows = [p for _, p in pairs]
    # 按错误事件加权，而非先求每题比例再平均；没有错误时自愈率不适用。
    sql_errors = sum(p.metadata.get("sql_error_count", 0) for p in rows)
    sql_healed = sum(p.metadata.get("sql_self_heal_count", 0) for p in rows)
    return {"n": len(rows), "exact_match": mean(em), "token_f1": mean(f1),
            "recall_at_5": mean(chunk_recall), "doc_recall_at_5": mean(doc_recall),
            "retrieval_chunk_n": len(chunk_recall), "retrieval_doc_n": len(doc_recall),
            "sql_exec_success_rate": mean(sql), "sql_first_pass_success_rate": mean(first_sql),
            "sql_n": len(sql), **abstention_scores(gold_flags, predicted_flags),
            "sql_error_count": sql_errors, "sql_self_heal_count": sql_healed,
            "sql_self_heal_rate": sql_healed / sql_errors if sql_errors else None,
            "avg_tool_steps": mean([p.metadata.get("tool_steps", 0) for p in rows]),
            "unanswerable_n": sum(gold_flags),
            "latency_p50_s": percentile([p.latency_ms / 1000 for p in rows], 50),
            "latency_p95_s": percentile([p.latency_ms / 1000 for p in rows], 95),
            "avg_prompt_tokens": mean([p.prompt_tokens for p in rows]),
            "avg_completion_tokens": mean([p.completion_tokens for p in rows]),
            "total_cost_rmb": sum(p.cost_rmb for p in rows),
            "citation_precision": citation_precision(rows), "sentence_faithfulness": sentence_faithfulness(rows),
            **conflict_detection_f1(questions, rows), **route_distribution(rows),
            "compression_event_count": sum(len(p.metadata.get("compression_events", [])) for p in rows)}


def markdown_summary(summary):
    """把汇总字典转换为 Markdown 表格，None 显示为 N/A。"""
    labels = {
        "n": "题数", "exact_match": "完全匹配率（EM）", "token_f1": "Token F1",
        "recall_at_5": "块召回率@5", "doc_recall_at_5": "文档召回率@5",
        "retrieval_chunk_n": "块检索适用题数", "retrieval_doc_n": "文档检索适用题数",
        "sql_exec_success_rate": "SQL 执行成功率", "sql_first_pass_success_rate": "SQL 首次执行成功率",
        "sql_n": "SQL 适用题数", "abstention_f1": "拒答 F1", "abstention_accuracy": "拒答准确率",
        "sql_error_count": "SQL 错误次数", "sql_self_heal_count": "SQL 自愈次数",
        "sql_self_heal_rate": "SQL 自愈率", "avg_tool_steps": "平均工具步数",
        "unanswerable_n": "不可回答题数", "latency_p50_s": "P50 延迟（秒）", "latency_p95_s": "P95 延迟（秒）",
        "avg_prompt_tokens": "平均输入 Token", "avg_completion_tokens": "平均输出 Token",
        "total_cost_rmb": "总费用（元）",
        "citation_precision": "引用准确率", "sentence_faithfulness": "句级忠实度",
        "conflict_n": "冲突核验适用题数", "conflict_detection_precision": "冲突检测精确率",
        "conflict_detection_recall": "冲突检测召回率", "conflict_detection_f1": "冲突检测 F1",
        "route_distribution": "入口路由分布", "route_n": "路由题数", "escalated_n": "升级题数",
        "escalation_rate": "快通道升级率", "overall_escalation_rate": "全部题目升级率",
        "compression_event_count": "压缩事件数", "token_reduction_pct": "Token 降幅（%）",
        "memory_compression_n": "压缩比较题数", "memory_compression_paired_n": "压缩配对题数",
        "memory_compression_coverage": "压缩配对覆盖率",
        "memory_compression_consistency": "压缩前后回答一致率",
        "memory_compression_f1_retention": "压缩前后词项 F1 保持率",
    }
    lines = ["| 指标 | 数值 |", "| --- | ---: |"]
    for key, value in summary.items():
        shown = "N/A" if value is None else f"{value:.6g}" if isinstance(value, float) else str(value)
        lines.append(f"| {labels.get(key, key)} | {shown} |")
    return "\n".join(lines) + "\n"
