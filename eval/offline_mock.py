"""离线确定性冒烟响应器：从提示中的证据、表结构或结果行构造返回文本。

不接收金标准答案、gold SQL 或 qid；仅验证管道连通性，不代表真实模型能力。
显式返回估算 Token 用量，避免客户端缺省按最大输出额度记账。
"""

import json
import re

from scholar_harness.llm.pricing import estimate_input_tokens


def mock_response(**request):
    """接收 OpenAI 风格请求，返回文本、模型名与估算用量组成的响应字典。"""
    messages = request["messages"]
    body = json.loads(messages[-1]["content"])
    question = body["question"].lower()
    answer = "UNANSWERABLE"
    if "evidence" in body:
        # 用词项重叠挑选可见句子，不从评测答案中复制内容。
        words = set(re.findall(r"\w+", question))
        candidates = []
        for item in body["evidence"]:
            for sentence in re.split(r"(?<=[.!?])\s+|\n", item["text"]):
                score = len(words & set(re.findall(r"\w+", sentence.lower())))
                candidates.append((score, sentence, item["chunk_id"]))
        if candidates:
            score, sentence, chunk_id = max(candidates, key=lambda row: row[0])
            if score:
                answer = sentence.strip() + f" [doc:{chunk_id}]"
    elif "schemas" in body:
        schemas = body["schemas"]
        if schemas:
            def relevance(schema):
                """按问题与表名的重叠选择一张可见表，作为最简 SQL 冒烟。"""
                return sum(w in question for w in schema["table_name"].split("_") if len(w) > 2)
            schema = max(schemas, key=relevance)
            table = '"' + schema["table_name"].replace('"', '""') + '"'
            answer = f"SELECT COUNT(*) AS count FROM {table}" if "how many" in question else f"SELECT * FROM {table} LIMIT 1"
        else:
            answer = "SELECT NULL AS unavailable WHERE 0"
    elif "rows" in body:
        # SQL 回答只拼接真正查询到的行，不读取表外信息。
        rows = body["rows"]
        if rows:
            answer = " ; ".join(" | ".join(str(v) for v in row.values()) for row in rows) + " [sql:q1]"
    return {"model": request["model"], "choices": [{"message": {"content": answer}}],
            "usage": {"prompt_tokens": estimate_input_tokens(messages),
                      "completion_tokens": estimate_input_tokens([{"role": "assistant", "content": answer}])}}
