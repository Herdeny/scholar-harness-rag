"""离线读取评测检查点，以确定性规则归因；不调用模型，不把词面包含当作语义判分。"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

# 兼容 python eval/analyze_badcases.py 与 python -m eval.analyze_badcases。
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.metrics import NUMBER, exact_match, normalize_answer, numeric_match, strip_citations, token_f1
from scholar_harness.answers import is_unanswerable_text
from scholar_harness.contracts import EvalPrediction, EvalQuestion

CATEGORIES = {
    "false_abstention": ("可回答题误拒答", "先补齐缺失证据，再检查停止条件与拒答阈值。"),
    "missed_abstention": ("不可回答题未拒答", "显式检查问题要求的实验条件与指标是否存在。"),
    "conflict_missed_or_false_alarm": ("冲突漏报或误报", "同时核对双方来源、数值、split 与实验口径。"),
    "sql_error_unhealed": ("SQL 未自愈或空结果", "依据错误诊断重写列名与筛选条件，空结果时检查选表。"),
    "retrieval_miss": ("金标准证据未命中", "检查查询改写、候选召回和 CRAG 阈值，必要时读取相邻窗口。"),
    "verifier_over_prune": ("核验修剪后降分", "逐句对比草稿与支持证据，检查数值、实体及引用归属。"),
    "format_or_granularity_mismatch": ("格式或粒度不一致", "收紧答案粒度，并人工核对核心答案之外有无错误断言。"),
    "route_or_reasoning_error": ("路由、推理或抽取错误", "检查路由与证据到答案的映射；轨迹不足时先补充观测。"),
}


def read_jsonl(path):
    """逐行解析，损坏数据直接报错，避免静默漏算。"""
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def observed_ids(value):
    """只读取工具返回的块 ID，跳过 CRAG 丢弃项、参数与提示，避免把候选当证据。"""
    if isinstance(value, list):
        return set().union(*(observed_ids(item) for item in value))
    if not isinstance(value, dict):
        return set()
    ids = {str(value[key]).removeprefix("doc:") for key in ("chunk_id", "source_id") if value.get(key)}
    for key, item in value.items():
        if key not in {"filtered_out", "arguments", "messages", "schema_context"}:
            ids.update(observed_ids(item))
    return ids


def core_contained(answer, gold):
    """只标记完整核心词串或同单位数值；不能靠子串把 27.9 匹配到 127.9。"""
    if re.fullmatch(NUMBER, strip_citations(gold).lower()):
        return any(numeric_match(match.group(), gold) for match in
                   re.finditer(r"(?<![a-z0-9_.])" + NUMBER + r"(?![a-z0-9_.])", strip_citations(answer).lower()))
    core, text = normalize_answer(gold), normalize_answer(answer)
    return bool(core and re.search(r"(?<![a-z0-9])" + re.escape(core) + r"(?![a-z0-9])", text))


def attribute(question, prediction):
    """返回唯一主错因与审计字段；优先具体轨迹证据，其次拒答，再查核心词与检索。"""
    q, p = question, prediction
    m = p.metadata
    golds = ["UNANSWERABLE"] if q.is_unanswerable else q.gold_answers
    abstained = p.is_unanswerable or is_unanswerable_text(p.answer)
    score = lambda text, fn: max((fn(text, g) for g in golds), default=0.0)
    em = 1.0 if q.is_unanswerable and abstained else score(p.answer, exact_match)
    f1 = 1.0 if q.is_unanswerable and abstained else score(p.answer, token_f1)
    verification = m.get("verification") or {}
    detected = m.get("conflict_detected", verification.get("conflict_detected"))
    # 无核验标签时只识别明确的冲突陈述；否定句优先，避免“无冲突”被误判。
    if detected is None:
        text = strip_citations(p.answer).lower()
        negative = re.search(r"无冲突|没有冲突|不存在.*冲突|(?<!不)一致|no conflict|no contradiction|\bconsistent\b", text)
        detected = bool(not negative and re.search(r"冲突|矛盾|不一致|\bconflict\b|\binconsistent\b|contradict|disagree", text))
    conflict_wrong = "has_conflict" in q.metadata and bool(q.metadata["has_conflict"]) != bool(detected)
    audit = {"em": em, "f1": f1, "conflict_detected": detected}
    if em == 1 and not conflict_wrong and abstained == q.is_unanswerable:
        return None, audit
    steps = m.get("turn_trace", {}).get("steps", m.get("trace", []))
    sql, seen, tools = [], set(p.retrieved_chunk_ids), []
    for step in steps:
        name = step.get("tool_name") or step.get("tool") or step.get("stage") or step.get("kind", "事件")
        result = step.get("result_summary", step.get("result", {}))
        result = result.get("result", result) if isinstance(result, dict) else {}
        tools.append(str(name))
        if name == "query_sql" and step.get("result_summary", step).get("purpose") != "schema_selection":
            sql.append(result)
        if step.get("stage") not in {"hybrid_retrieve", "rerank"}:
            seen.update(observed_ids(result))
    audit.update(route=m.get("route") or m.get("turn_trace", {}).get("route", "未记录"),
                 tools=tools, gold_hits=sorted(seen & set(q.gold_chunk_ids)))
    draft = verification.get("original_answer")
    audit.update(draft=draft, draft_f1=score(draft, token_f1) if draft is not None else None,
                 last_sql={key: sql[-1].get(key) for key in ("ok", "row_count", "error_type", "error_message")} if sql else None)
    # 追加说明可能拉低词项 F1，但没有删改草稿，不应归咎于核验修剪。
    pruned = draft is not None and normalize_answer(draft) not in normalize_answer(p.answer)
    if pruned and not q.is_unanswerable and (score(draft, token_f1) > f1 or any(
            core_contained(draft, g) and not core_contained(p.answer, g) for g in golds)):
        return "verifier_over_prune", audit
    if conflict_wrong:
        return "conflict_missed_or_false_alarm", audit
    if q.is_unanswerable and not abstained:
        return "missed_abstention", audit
    if not q.is_unanswerable and (m.get("sql_exec_ok") is False or
            (sql and (sql[-1].get("ok") is False or sql[-1].get("rows") == []))):
        return "sql_error_unhealed", audit
    if not q.is_unanswerable and abstained:
        return "false_abstention", audit
    conflict_values = [str(q.metadata[k]) for k in ("value_a", "value_b") if k in q.metadata]
    if any(core_contained(p.answer, gold) for gold in golds) or (
            len(conflict_values) == 2 and all(core_contained(p.answer, value) for value in conflict_values)):
        return "format_or_granularity_mismatch", audit
    if q.gold_chunk_ids and q.metadata.get("retrieval_eligible", True) and not audit["gold_hits"]:
        return "retrieval_miss", audit
    return "route_or_reasoning_error", audit


def analyze(runs_dir, data_dir):
    """递归扫描单次运行或试跑根目录；按数据集、切片、qid 对齐，缺失金标准立即报错。"""
    files = sorted(Path(runs_dir).rglob("predictions.jsonl"))
    if not files:
        raise FileNotFoundError(f"未找到 predictions.jsonl：{runs_dir}")
    questions, totals, badcases = {}, Counter(), []
    for path in files:
        manifest = json.loads((path.parent / "run.json").read_text(encoding="utf-8"))
        settings = manifest.get("settings", manifest)
        dataset, split = settings["dataset"], settings["split"]
        boundary = dataset.startswith("scholar_bench_")
        source = Path(data_dir) / ("scholar_bench" if boundary else dataset)
        source = source / ("boundary" if boundary else "") / f"{split}.jsonl"
        if source not in questions:
            rows = [EvalQuestion.model_validate(row) for row in read_jsonl(source)]
            questions[source] = {q.qid: q for q in rows}
        for row in read_jsonl(path):
            p = EvalPrediction.model_validate(row)
            q = questions[source][p.qid]
            provider, system = p.provider or settings["provider"], settings.get("system", p.baseline)
            totals[provider, system] += 1
            category, audit = attribute(q, p)
            if category:
                badcases.append(dict(run=str(path.parent), provider=provider, system=system, dataset=dataset,
                    qid=q.qid, question=q.question, gold_answers=q.gold_answers, answer=p.answer,
                    category=category, audit=audit, suggestion=CATEGORIES[category][1]))
    return {"runs_dir": str(runs_dir), "data_dir": str(data_dir), "run_count": len(files),
            "overview": [dict(provider=p, system=s, total=n,
                badcases=sum(b["provider"] == p and b["system"] == s for b in badcases))
                for (p, s), n in sorted(totals.items())],
            "distribution": {key: sum(b["category"] == key for b in badcases) for key in CATEGORIES},
            "badcases": badcases}


def markdown_report(result):
    """生成中文报告；比例分母显式给出，空类别保留，真实样例按扫描顺序选取。"""
    clean = lambda value: (str(value)[:650] + ("…（节选）" if len(str(value)) > 650 else "")).replace("|", "\\|").replace("\n", "<br>").rstrip()
    n = sum(row["total"] for row in result["overview"])
    bad = len(result["badcases"])
    lines = ["# M4 错题自动归因分析", "", f"数据：`{result['runs_dir']}`；金标准：`{result['data_dir']}`。",
        f"共 {result['run_count']} 组运行、{n} 条预测、{bad} 条失分或边界判断错误；本次离线分析新增云费用为 0.0 RMB。", "",
        "Bad Case 定义：EM<1，或拒答/冲突判断与标签不符；不等同于人工语义判错。每条只归入一个主因。",
        "优先级：草稿被删改且 F1 降分/核心答案被删 → 冲突误判 → 漏拒答 → SQL 失败/空结果 → 误拒答 → 核心词包含 → 检索未命中 → 路由/推理。",
        "词面包含仅提示格式或粒度问题，不证明整段回答正确；轨迹缺失或无金标准块时，兜底类不能证明证据已命中。",
        "冲突标签缺失时使用明确措辞规则，不能代替专门的冲突 F1；候选召回及 CRAG 丢弃块不视为最终证据。",
        "冲突判断正确且双方标注数值均出现时，列为格式/粒度候选；只追加说明导致 F1 下降不算核验过度修剪。",
        "下文长问题、答案与草稿超过 650 字符时展示节选；完整字段可用 --output-json 导出。", "",
        "## 总览", "", "| 后端 | 基线 | 总样本数 | Bad Case 数 | 占总样本 |", "| --- | --- | ---: | ---: | ---: |"]
    for row in result["overview"]:
        lines.append(f"| {row['provider']} | {row['system']} | {row['total']} | {row['badcases']} | {row['badcases']/row['total']:.1%} |")
    lines += ["", "## 错因分布", "", "| 主错因 | 说明 | 数量 | 占全部 Bad Case |", "| --- | --- | ---: | ---: |"]
    for key, count in result["distribution"].items():
        lines.append(f"| {key} | {CATEGORIES[key][0]} | {count} | {count / bad if bad else 0:.1%} |")
    lines += ["", "## 典型错例剖析", ""]
    for key, (label, _) in CATEGORIES.items():
        examples = [row for row in result["badcases"] if row["category"] == key][:2]
        lines += [f"### {label}（{key}）", ""]
        if not examples:
            lines += ["本次切片未观察到该类，不构造样例。", ""]
        for row in examples:
            audit = row["audit"]
            lines += [f"- `{row['qid']}`：{row['provider']} / {row['system']} / {row['dataset']}",
                f"- 问题：{clean(row['question'])}", f"- 金标准：{clean('；'.join(row['gold_answers']))}",
                f"- 系统输出：{clean(row['answer'])}",
                f"- 轨迹：路由 `{audit['route']}`；工具/阶段：{clean(' → '.join(audit['tools'])) or '无'}；金块命中：{clean(audit['gold_hits'])}；最后 SQL：{clean(audit['last_sql'])}。",
                f"- 分数：EM={audit['em']:.3f}，F1={audit['f1']:.3f}，草稿 F1={audit['draft_f1']}；冲突判断={audit['conflict_detected']}。",
                f"- 改进建议：{row['suggestion']}", ""]
            if key == "verifier_over_prune":
                lines += [f"- 核验前草稿：{clean(audit['draft'])}", ""]
    return "\n".join(lines).rstrip() + "\n"


def main(argv=None):
    """支持位置参数单运行目录或 --runs-dir 根目录，JSON 与报告均按需写出。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", nargs="?", type=Path)
    parser.add_argument("--runs-dir", type=Path)
    local = Path("data/processed")
    parser.add_argument("--data-dir", type=Path, default=local if local.exists() else Path("/home/wzh/scholar-harness-rag/data/processed"))
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-report", type=Path)
    args = parser.parse_args(argv)
    result = analyze(args.runs_dir or args.run_dir or Path("eval/runs/m3_real_pilot"), args.data_dir)
    for path, content in [(args.output_json, json.dumps(result, ensure_ascii=False, indent=2) + "\n"),
                          (args.output_report, markdown_report(result))]:
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
    print(json.dumps(result["distribution"], ensure_ascii=False))
    return result


if __name__ == "__main__":
    main()
