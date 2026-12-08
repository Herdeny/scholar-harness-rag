"""基线公用函数：统一生成调用，并把 Token、费用与轨迹汇总为预测记录。"""

import re
from time import perf_counter

from scholar_harness.answers import is_unanswerable_text
from scholar_harness.contracts import EvalPrediction


def generate(client, messages, responses, trace):
    """通过 UnifiedLLMClient 生成文本，同时保存消息、用量与缓存命中情况。"""
    start = perf_counter()
    response = client.chat(messages, max_tokens=512)
    responses.append(response)
    trace.append({"tool": "llm", "messages": messages, "answer": response.content,
                  "usage": response.usage.model_dump(), "cached": response.cached,
                  "latency_ms": (perf_counter() - start) * 1000})
    return response.content.strip()


def prediction(question, client, baseline, answer, start, responses, trace, **fields):
    """累计本题所有生成调用的 Token、实际成本与端到端耗时，返回 EvalPrediction。"""
    return EvalPrediction(
        qid=question.qid, baseline=baseline, provider=client.provider, model=client.model,
        answer=answer, is_unanswerable=is_unanswerable_text(answer),
        citations=re.findall(r"\[(?:doc|sql):[^\]]+\]", answer),
        latency_ms=(perf_counter() - start) * 1000,
        prompt_tokens=sum(r.usage.prompt_tokens for r in responses),
        completion_tokens=sum(r.usage.completion_tokens for r in responses),
        cost_rmb=sum(r.cost_rmb for r in responses),
        metadata={"trace": trace, **fields.pop("metadata", {})}, **fields)
