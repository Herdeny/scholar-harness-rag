"""M3 离线流程响应器：只解析自然语言问题、会话账本和真实工具结果。

中文边界题使用公开的题型模板适配；不接收 qid、gold、resolved_question 或标签。
所有数字来自工具结果，不能将本文件的规则结果用作真实模型准确率。
"""

import json
import re

from eval.m2_mock import m2_response, reply, rows_text, sql_for_question
from scholar_harness.baselines.b2_pure_sql import sql_literal
from scholar_harness.tools.toolbox import supplied_evidence
from scholar_harness.verifier import split_sentences


def boundary_sql(question, history, observations):
    """从可见标题与首轮返回实体构造只读查询，指代依赖账本而非评测元数据。"""
    titles = re.findall(r"《([^》]+)》", question)
    title = titles[0] if titles else None
    initial = next((h["question"] for h in history if "按 result_id 升序" in h["question"]), "")
    initial_titles = re.findall(r"《([^》]+)》", initial)
    if not title and initial_titles:
        title = initial_titles[0]
    if "按 result_id 升序" in question:
        match = re.search(r"》在 (.*?) 的 (.*?) 记录中，按 result_id 升序的第 (\d+) 条", question)
        if match:
            dataset, metric, ordinal = match.groups()
            return ("SELECT p.paper_id,m.model_id,p.title,m.model_name,r.metric_value FROM metrics_results r "
                "JOIN papers p USING(paper_id) JOIN models m USING(model_id) JOIN datasets d USING(dataset_id) "
                f"WHERE p.title={sql_literal(title)} AND d.dataset_name={sql_literal(dataset)} "
                f"AND r.metric_name={sql_literal(metric)} ORDER BY r.result_id LIMIT 1 OFFSET {int(ordinal) - 1}")
    if "再只看刚才那个模型" in question:
        rows = [row for result in observations for row in result.get("rows", []) if "model_id" in row]
        if rows:
            row = rows[0]
            return ("SELECT d.dataset_name,r.metric_name,MAX(r.metric_value) FROM metrics_results r "
                "JOIN datasets d USING(dataset_id) "
                f"WHERE r.paper_id={sql_literal(row['paper_id'])} AND r.model_id={sql_literal(row['model_id'])} "
                "GROUP BY d.dataset_id,r.metric_name ORDER BY d.dataset_id,r.metric_name")
    record = re.search(r"实验记录 (\S+) 中", question)
    if record:
        return f"SELECT metric_value FROM metrics_results WHERE result_id={sql_literal(record[1])}"
    if title and "上下文窗口为" in question:
        window = re.search(r"上下文窗口为 (\d+) tokens", question)[1]
        return ("SELECT r.metric_value FROM metrics_results r JOIN papers p USING(paper_id) "
                f"WHERE p.title={sql_literal(title)} AND r.setting_notes LIKE {sql_literal('%' + window + '%')}")
    metric = re.search(r"上报告的 (.*?) 是多少", question)
    if title and metric:
        return ("SELECT r.metric_value FROM metrics_results r JOIN papers p USING(paper_id) "
                f"WHERE p.title={sql_literal(title)} AND lower(r.metric_name)=lower({sql_literal(metric[1])})")
    if title and "最佳实验得分" in question:
        return ("SELECT r.metric_value FROM metrics_results r JOIN papers p USING(paper_id) "
                f"WHERE p.title={sql_literal(title)} ORDER BY r.metric_value DESC LIMIT 1")
    if title:
        return f"SELECT paper_id,title FROM papers WHERE title={sql_literal(title)}"
    return None


def m3_response(**request):
    """快通道使用同一规则；慢循环按完整工具消息与压缩账本继续取证。"""
    messages = request["messages"]
    system = messages[0]["content"]
    if system.startswith("只读探索论文"):
        return m2_response(**request)
    # 快通道消息明确封装为 question/evidence，不依赖动态循环的工具协议。
    if len(messages) == 2 and messages[1]["content"].lstrip().startswith("{"):
        body = json.loads(messages[1]["content"])
        if "question" in body and "evidence" in body and isinstance(body["evidence"], dict):
            question, evidence = body["question"], body["evidence"]
            if system.startswith("根据结构"):
                sql = sql_for_question(question) or boundary_sql(question, [], [])
                if not sql:
                    tables = evidence.get("tables", [])
                    sql = (f"SELECT COUNT(*) AS count FROM {tables[0]['table_name']}"
                           if tables and "how many" in question.lower() else "SELECT NULL WHERE 0")
                return reply(request, sql)
            if "rows" in evidence:
                rows = [{k: v for k, v in row.items() if k not in {"paper_id", "model_id"}}
                        for row in evidence["rows"]]
                return reply(request, rows_text(rows) + " " + evidence["citation"] if rows else "UNANSWERABLE")
            hits = evidence.get("hits", [])
            if hits:
                return reply(request, hits[0]["text"].split("\n\n")[0] + " " + hits[0]["citation"])
            return reply(request, "UNANSWERABLE")
    question, observations, history, remembered_docs = messages[1]["content"], [], [], []
    for message in messages:
        if message["role"] == "tool":
            observations.append(json.loads(message["content"]))
        elif message.get("content", "").startswith("Working Memory Ledger\n"):
            ledger = json.loads(message["content"].split("\n", 1)[1])
            history = ledger.get("turn_history", history)
            # 保留来源与可解析 SQL 结果；截断的长摘要不能作为完整查询行使用。
            for fact in ledger.get("verified_facts", []):
                if fact["source_id"].startswith("doc:"):
                    remembered_docs.append({"paper_id": fact["source_id"][4:].split("#")[0],
                        "text": fact.get("snippet", fact["claim"])[:320], "citation": f"[{fact['source_id']}]"})
                if fact["source_id"].startswith("sql:"):
                    try:
                        rows = json.loads(fact.get("snippet", ""))
                    except json.JSONDecodeError:
                        continue
                    observations.insert(0, {"ok": True, "rows": rows, "historical": True,
                                            "citation": f"[{fact['source_id']}]"})
    available = {t["function"]["name"] for t in request.get("tools", [])}
    provided = supplied_evidence(question)
    if provided:
        # 只逐字呈报双方材料；冲突结论由真实 SelfRAGVerifier 计算，不读取标签。
        return reply(request, "\n".join(f"{f['claim'].split('原表片段：')[0].strip()} [{f['source_id']}]"
                                       for f in provided["verified_facts"]))
    is_boundary = any(term in question for term in ["《", "这篇论文", "刚才那个模型", "最初那篇", "仅依据 Scholar-Bench 语料"])
    if not is_boundary:
        return m2_response(**request)
    sql_results = [r for r in observations if "sql" in r]
    successful = [r for r in observations if r.get("ok") and r.get("rows")]
    if "仅依据 Scholar-Bench 语料回答" in question:
        if not any("hits" in r for r in observations) and "search_docs" in available:
            return reply(request, tool="search_docs", arguments={"query": question})
        return reply(request, "UNANSWERABLE")
    if sql_results and not sql_results[-1].get("rows"):
        return reply(request, "UNANSWERABLE")
    # 历史 SQL 不替代本轮执行；首轮实体仍可用于递进筛选。
    sections = re.findall(r"“([^”]+)”", question)
    if not sql_results and "query_sql" in available and not (sections and successful):
        sql = boundary_sql(question, history, observations)
        if sql:
            return reply(request, tool="query_sql", arguments={"sql": sql})
    if sections and successful:
        first_question = next((h["question"] for h in history if "按 result_id 升序" in h["question"]), question)
        initial_titles = re.findall(r"《([^》]+)》", first_question)
        titles = re.findall(r"《([^》]+)》", question)
        wanted = ([initial_titles[0], titles[-1]] if "对比" in question and initial_titles and titles else
                  [initial_titles[0]] if initial_titles else titles)
        known = {row.get("title"): row.get("paper_id") for r in observations for row in r.get("rows", [])}
        windows = [r for r in observations if "chunks" in r]
        docs = [h for r in windows for h in r["chunks"]] + remembered_docs
        for title, section in zip(wanted, sections):
            if title not in known:
                return reply(request, tool="query_sql", arguments={"sql":
                    f"SELECT paper_id,title FROM papers WHERE title={sql_literal(title)}"})
            paper = known[title]
            if any(h["paper_id"] == paper for h in docs):
                continue
            directories = [r for r in observations if r.get("paper_id") == paper and "sections" in r]
            if not directories:
                return reply(request, tool="list_paper_sections", arguments={"paper_id": paper})
            if not any(r.get("paper_id") == paper for r in windows):
                matches = [s for s in directories[-1]["sections"] if s["section_path"] == section]
                if not matches:
                    return reply(request, "UNANSWERABLE")
                return reply(request, tool="read_doc_window", arguments={"paper_id": paper,
                    "chunk_id": matches[0]["first_chunk_id"], "before": 0, "after": 0})
        chosen = [next(h for h in docs if h["paper_id"] == known[title]) for title in wanted]
        # 固定使用账本可保留的短段落验证压缩一致性，不宣称完成逐字长文生成评测。
        return reply(request, "\n".join(sentence + " " + h["citation"]
            for h in chosen for sentence in split_sentences(h["text"][:320])))
    if successful:
        rows = [{k: v for k, v in row.items() if k not in {"paper_id", "model_id"}}
                for row in successful[-1]["rows"]]
        return reply(request, rows_text(rows) + " " + successful[-1]["citation"])
    return reply(request, "UNANSWERABLE")
