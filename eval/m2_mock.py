"""M2 离线规则响应器：只用问题与可见证据，验证流程，不代表语言模型质量。

支持 Scholar-Bench 的统计、明确章节直查和表格接正文模板。SQL 规则属于公开的
开发样本适配逻辑，不接收 qid、金答案、gold SQL，也不直接打开数据库或语料。
跨源题主动使用一次错误列名，随后仅按 SQLite 返回的 Schema 修复，用于自愈注入实验。
"""

import json
import re

from eval.offline_mock import mock_response
from scholar_harness.baselines.b2_pure_sql import sql_literal
from scholar_harness.llm.pricing import estimate_input_tokens


def reply(request, text="", tool=None, arguments=None):
    """构造原生函数调用及估算用量，让缓存和主循环仍走真实客户端。"""
    message = {"content": text}
    if tool:
        message["tool_calls"] = [{"id": "m2_call", "type": "function", "function": {
            "name": tool, "arguments": json.dumps(arguments or {}, ensure_ascii=False)}}]
    return {"model": request["model"], "choices": [{"message": message}],
        "usage": {"prompt_tokens": estimate_input_tokens(request["messages"]),
                  "completion_tokens": estimate_input_tokens([message])}}


def quoted_section(question):
    """问题自身给出的章节路径可用于目录匹配，不从评测标签定位证据。"""
    match = re.search(r"(?:in|of) '([^']+)'", question)
    return match[1] if match else None


def title_in_question(question):
    """只解析自然语言中明确写出的论文全名。"""
    match = re.match(r"How does (.+?) describe its approach|For (.+?), return", question)
    return (match[1] or match[2]) if match else None


def rows_text(rows):
    """按 SQL 返回的列顺序渲染，不对数据库结果做金答案适配。"""
    return " ; ".join(" | ".join(str(v) for v in row.values()) for row in rows)


def sql_for_question(question):
    """按常见统计意图构造 SQL；具体数值和论文 ID 全部由真实 SQLite 求出。"""
    lower = question.lower()
    title = title_in_question(question)
    if lower.startswith("how does") and title:
        return f"SELECT paper_id,title FROM papers WHERE lower(title)=lower({sql_literal(title)})"
    if lower.startswith("for ") and title:
        return ("SELECT p.paper_id,m.model_name,d.dataset_name,r.metric_name,r.metric_value,r.source_table_ref "
            "FROM metrics_results r JOIN papers p USING(paper_id) JOIN models m USING(model_id) "
            "JOIN datasets d USING(dataset_id) "
            f"WHERE lower(p.title)=lower({sql_literal(title)}) ORDER BY r.result_id LIMIT 1")
    if "three papers" in lower or "two papers" in lower:
        limit = 2 if "two papers" in lower else 3
        return ("SELECT p.paper_id,p.title,COUNT(*) AS n FROM papers p JOIN metrics_results r "
            f"USING(paper_id) GROUP BY p.paper_id ORDER BY n DESC,p.paper_id LIMIT {limit}")
    if "highest" in lower or "average" in lower:
        dataset = re.search(r"recorded (\w+) (?:accuracy|F1)|highest (\w+) F1", question, re.I)
        if dataset:
            name = dataset[1] or dataset[2]
            metric = "F1" if "f1" in lower else "accuracy"
            condition = f"d.dataset_name={sql_literal(name)} AND r.metric_name={sql_literal(metric)}"
            if "model settings" in lower:
                return ("SELECT p.title,m.model_name,d.dataset_name,r.metric_value FROM papers p "
                    "JOIN metrics_results r USING(paper_id) JOIN models m USING(model_id) "
                    f"JOIN datasets d USING(dataset_id) WHERE {condition} "
                    "ORDER BY r.metric_value DESC,r.result_id LIMIT 1")
            aggregate = "ROUND(AVG(r.metric_value),3)" if "average" in lower else "MAX(r.metric_value)"
            return (f"SELECT {aggregate} FROM metrics_results r JOIN datasets d USING(dataset_id) "
                    f"WHERE {condition}")
    if "earliest" in lower and "latest" in lower:
        return "SELECT MIN(year),MAX(year) FROM papers"
    if "how many" in lower:
        if "distinct benchmarks" in lower:
            return "SELECT COUNT(DISTINCT dataset_id) FROM metrics_results"
        if "reported baselines" in lower:
            year = re.search(r"\b20\d\d\b", question)[0]
            return ("SELECT COUNT(*) FROM metrics_results r JOIN papers p USING(paper_id) "
                    f"WHERE p.year={year} AND r.is_reported_baseline=1")
        if "attributed to" in lower:
            name = question.split("attributed to the ", 1)[-1].split(" paper")[0]
            return ("SELECT COUNT(*) FROM metrics_results r JOIN papers p USING(paper_id) "
                    f"WHERE lower(p.title) LIKE lower({sql_literal(name + '%')})")
        table = "citations" if "citation" in lower else "metrics_results" if "metric" in lower else "papers"
        year = re.search(r"\b20\d\d\b", question)
        return f"SELECT COUNT(*) FROM {table}" + (f" WHERE year={year[0]}" if year else "")
    return None


def m2_response(**request):
    """固定流水线按阶段回应；动态 Harness 每次仅根据已有观测选择下一工具。"""
    messages = request["messages"]
    system = messages[0]["content"]
    if system.startswith("只读探索论文"):
        results = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        hits = [h for r in results for h in r.get("hits", r.get("chunks", []))]
        if hits:
            return reply(request, hits[0]["text"][:320] + " " + hits[0]["citation"])
        paper = system.split("论文 ", 1)[1].split("，", 1)[0]
        directories = [r for r in results if "sections" in r]
        if directories:
            sections = [s for s in directories[-1]["sections"] if s["section_type"] == "method"]
            if sections:
                return reply(request, tool="read_doc_window", arguments={"paper_id": paper,
                    "chunk_id": sections[0]["first_chunk_id"], "before": 0, "after": 0})
            return reply(request, "未找到方法章节。")
        if results:
            # CRAG 全部低相关后换目录与窗口，不能反复请求同一个无进展检索。
            return reply(request, tool="list_paper_sections", arguments={"paper_id": paper})
        return reply(request, tool="search_docs", arguments={"query": messages[1]["content"],
            "section_types": ["method"], "top_k": 1})
    if "Rewrite the question" in system:
        return reply(request, json.loads(messages[-1]["content"])["question"])
    if "Decide whether" in system:
        return reply(request, "SUFFICIENT")
    if "supplied evidence" in system:
        body = json.loads(messages[-1]["content"])
        section = quoted_section(body["question"])
        candidates = [e for e in body["evidence"] if section and e.get("section_path") == section]
        if candidates:
            hit = candidates[0]
            return reply(request, hit["text"].split("\n\n")[0] + f" [doc:{hit['chunk_id']}]")
        return mock_response(**request)

    question = messages[1]["content"]
    observations = []
    for message in messages:
        if message["role"] == "tool":
            observations.append(json.loads(message["content"]))
        elif message.get("content", "").startswith("Working Memory Ledger\n"):
            # 压缩后仍可从已验证事实恢复 SQL 行；不读取任何外部答案。
            ledger = json.loads(message["content"].split("\n", 1)[1])
            for fact in ledger["verified_facts"]:
                if fact["source_id"].startswith("doc:"):
                    observations.append({"hits": [{"paper_id": fact["source_id"][4:].split("#")[0],
                        "text": fact.get("snippet") or fact["claim"], "citation": f"[{fact['source_id']}]"}]})
                if fact["source_id"].startswith("sql:"):
                    snippet = fact.get("snippet", "")
                    try:
                        rows = json.loads(snippet)
                    except json.JSONDecodeError:
                        continue  # 过长摘要不能当作完整 SQL 结果使用。
                    observations.append({"sql": ledger["query_history"][-1], "ok": True,
                        "rows": rows, "citation": f"[{fact['source_id']}]"})
    available = {t["function"]["name"] for t in request.get("tools", [])}
    sql_results = [r for r in observations if "sql" in r]
    successful = [r for r in sql_results if r.get("ok")]
    if not observations and "inspect_schema" in available:
        return reply(request, tool="inspect_schema")
    if sql_results and not sql_results[-1].get("ok"):
        error = sql_results[-1]
        columns = {c["name"] for t in error.get("schema_context", []) for c in t["columns"]}
        if "metric_value" in columns:
            return reply(request, tool="query_sql", arguments={
                "sql": error["sql"].replace("metric_score", "metric_value")})
        return reply(request, "UNANSWERABLE")
    if not sql_results and "query_sql" in available:
        sql = sql_for_question(question)
        if sql:
            # 故障注入有明确错误诊断，修复分支必须先确认真实 Schema 存在该列。
            if question.startswith("For "):
                sql = sql.replace("r.metric_value", "r.metric_score")
            return reply(request, tool="query_sql", arguments={"sql": sql})
    section = quoted_section(question)
    if successful and section:
        rows = successful[-1]["rows"]
        if not rows:
            return reply(request, "UNANSWERABLE")
        paper = rows[0]["paper_id"]
        directories = [r for r in observations if "sections" in r]
        windows = [r for r in observations if "chunks" in r]
        if not directories and not windows:
            return reply(request, tool="list_paper_sections", arguments={"paper_id": paper})
        if not windows:
            matches = [s for s in directories[-1]["sections"] if s["section_path"] == section]
            if not matches:
                return reply(request, "UNANSWERABLE")
            return reply(request, tool="read_doc_window", arguments={"paper_id": paper,
                "chunk_id": matches[0]["first_chunk_id"], "before": 0, "after": 0})
        hit = windows[-1]["chunks"][0]
        method = hit["text"].split("\n\n")[0] + " " + hit["citation"]
        if question.startswith("For "):
            row = {k: v for k, v in rows[0].items() if k != "paper_id"}
            return reply(request, rows_text([row]) + " " + successful[-1]["citation"] + " | Method: " + method)
        return reply(request, method)
    if successful:
        if "compare their methods" in question.lower():
            explored = [r for r in observations if "papers" in r]
            if "explore_papers" not in available:
                # 子代理消融仍能顺序读文，不能反复调用已从工具列表删除的函数。
                hits = [h for r in observations for h in r.get("hits", [])]
                for row in successful[-1]["rows"]:
                    if not any(h["paper_id"] == row["paper_id"] for h in hits):
                        return reply(request, tool="search_docs", arguments={"query": "Explain the retrieval method.",
                            "paper_ids": [row["paper_id"]], "section_types": ["method"], "top_k": 1})
                findings = " ; ".join(h["text"][:320] + " " + h["citation"] for h in hits)
                return reply(request, rows_text(successful[-1]["rows"]) + " " +
                             successful[-1]["citation"] + " ; " + findings)
            if not explored:
                return reply(request, tool="explore_papers", arguments={
                    "sub_question": "Explain the retrieval method and memory design.",
                    "paper_ids": [r["paper_id"] for r in successful[-1]["rows"]]})
            findings = " ; ".join(p["findings"] for p in explored[-1]["papers"])
            return reply(request, rows_text(successful[-1]["rows"]) + " " +
                successful[-1]["citation"] + " ; " + findings)
        # 用于衔接后续跨论文比较的两篇候选保留 paper_id；普通 Top-3 输出仅标题和计数。
        rows = [{k: v for k, v in row.items() if k != "paper_id"} for row in successful[-1]["rows"]]
        return reply(request, rows_text(rows) + " " + successful[-1]["citation"])
    hits = [h for r in observations for h in r.get("hits", [])]
    if hits:
        return reply(request, hits[0]["text"] + " " + hits[0]["citation"])
    if "search_docs" in available:
        return reply(request, tool="search_docs", arguments={"query": question})
    return reply(request, "UNANSWERABLE")
