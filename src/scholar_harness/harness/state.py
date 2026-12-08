"""结构化工作记忆：先把证据绑定来源，再折叠冷观测，保留最近的完整工具轮。"""

import json
import math

from pydantic import BaseModel, Field


class VerifiedFact(BaseModel):
    """工具已返回的证据摘要；source_id 是压缩后仍能追溯原文的锚点。"""
    source_id: str
    claim: str
    snippet: str = ""


class AgentState(BaseModel):
    """单个会话的账本；轮间延续事实与对话，不共享其他 runner 的状态。"""
    question: str
    verified_facts: list[VerifiedFact] = Field(default_factory=list)
    pending_subgoals: list[str] = Field(default_factory=list)
    query_history: list[str] = Field(default_factory=list)
    conflict_notes: list[str] = Field(default_factory=list)
    turn_history: list[dict] = Field(default_factory=list)

    def observe(self, name: str, arguments: dict, result: dict) -> int:
        """从文档命中、SQL 行和子代理提纯结果取证，返回新增证据数。"""
        query = arguments.get("query", arguments.get("sql", arguments.get("pattern")))
        if query and query not in self.query_history:
            self.query_history.append(query)
        facts = list(result.get("verified_facts", []))
        for hit in result.get("hits", result.get("chunks", result.get("matches", []))):
            # 真实工具箱使用完整 chunk_id；兼容测试或外部工具的局部块 ID。
            source = hit.get("source_id") or hit.get("citation", "").strip("[]")
            if not source:
                chunk_id = hit["chunk_id"]
                source = f"doc:{chunk_id}" if "#" in chunk_id else f"doc:{hit['paper_id']}#{chunk_id}"
            text = hit.get("text", hit.get("snippet", ""))
            facts.append({"source_id": source, "claim": text[:320], "snippet": text[:480]})
        if name == "query_sql" and result.get("ok") and result.get("rows"):
            source = result.get("source_id") or result.get("sql_ref")
            if source:
                text = json.dumps(result["rows"], ensure_ascii=False)
                # SQL 行是可直接复用的结构化事实，截断 JSON 会丢失实体并破坏后续指代。
                facts.append({"source_id": source, "claim": text[:320], "snippet": text})
        for paper in result.get("papers", []):
            for source in paper["citations"]:
                facts.append({"source_id": source.strip("[]"), "claim": paper["findings"][:320]})
        known = {(f.source_id, f.claim) for f in self.verified_facts}
        added = 0
        for item in facts:
            fact = VerifiedFact.model_validate(item)
            key = (fact.source_id, fact.claim)
            if key not in known:
                self.verified_facts.append(fact)
                known.add(key)
                added += 1
        for note in result.get("conflict_notes", []):
            if note not in self.conflict_notes:
                self.conflict_notes.append(note)
        return added


def estimate_messages_tokens(messages: list[dict]) -> int:
    """用 UTF-8 字节数 / 3 加每条消息固定开销估算，无需下载 tokenizer。"""
    return sum(math.ceil(len(json.dumps(m, ensure_ascii=False).encode("utf-8")) / 3) + 6
               for m in messages)


def compress_messages(messages: list[dict], state: AgentState, *, threshold_tokens: int = 10000,
                      keep_recent_observations: int = 1) -> tuple[list[dict], dict | None]:
    """折叠旧工具轮，保留开场消息、账本与热观测，避免留下悬空 tool_call_id。

    一个原生 assistant 消息可能请求多个工具，因此按完整 assistant/tool 消息组保留。
    再次压缩时替换旧账本，永远不把账本层层套入新账本。
    """
    before = estimate_messages_tokens(messages)
    if before <= threshold_tokens:
        return messages, None
    starts = [i for i, m in enumerate(messages)
              if m.get("role") == "assistant" and m.get("tool_calls")]
    # JSON fallback 也会在主循环规范成原生工具消息；独立 observation 兼容直接调用。
    if not starts:
        starts = [i for i, m in enumerate(messages) if m.get("role") in {"tool", "observation"}]
    if len(starts) <= keep_recent_observations:
        return messages, None
    cut = starts[-keep_recent_observations] if keep_recent_observations else len(messages)
    prefix_end = next((i for i, m in enumerate(messages) if m.get("role") == "assistant"), starts[0])
    prefix = [m for m in messages[:prefix_end] if not m.get("content", "").startswith("Working Memory Ledger\n")]
    ledger = {key: value for key, value in state.model_dump().items()
              if key in {"verified_facts", "pending_subgoals", "query_history", "conflict_notes"}}
    # 首轮实体和追问顺序是指代消解所需的证据，不能随冷工具观测一起丢弃。
    ledger["turn_history"] = [dict(question=h["question"], answer=h["answer"][:320])
                              for h in state.turn_history]
    summary = {"role": "user", "content": "Working Memory Ledger\n" + json.dumps(ledger, ensure_ascii=False)}
    compact = prefix + [summary] + messages[cut:]
    after = estimate_messages_tokens(compact)
    if after >= before:
        return messages, None
    return compact, {"triggered": True, "before_tokens": before, "after_tokens": after,
                     "saved_tokens": before - after, "folded_messages": cut - len(prefix)}
