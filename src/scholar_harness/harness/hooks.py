"""确定性护栏：写 SQL 在执行前阻断，重复或无进展探索先提醒、再强制收敛。"""

import json
import re
from difflib import SequenceMatcher

from scholar_harness.db.sqlite_runner import validate_readonly_sql


def pre_tool_hook(tool_name: str, arguments: dict) -> dict | None:
    """复用底层 SQL 白名单；拦截结果作为工具错误回送模型，不能触碰数据库。"""
    if tool_name == "query_sql":
        try:
            validate_readonly_sql(arguments.get("sql", ""), allow_explain=False)
        except ValueError as exc:
            return {"ok": False, "error_type": "forbidden_sql", "error_message": str(exc),
                    "blocked_by": "sql_whitelist_hook"}
    return None


class LoopBreaker:
    """记录调用签名与连续无进展计数；一次提醒后的下一次触发直接停止。"""

    def __init__(self, repeat_limit: int = 3):
        """熔断状态仅属于当前问题，不跨轮累积。"""
        self.repeat_limit = repeat_limit
        self.history: list[tuple[str, str]] = []
        self.no_progress = 0
        self.nudged = False

    def check(self, tool_name: str, arguments: dict, new_evidence_count: int | None = 0) -> dict | None:
        """排序参数键，归一化检索文本；近似比较只用于检索词，不篡改 SQL 字面量。"""
        normalized = dict(arguments)
        for key in ("query", "pattern"):
            if key in normalized:
                normalized[key] = " ".join(normalized[key].casefold().split())
        if "sql" in normalized:
            # 仅归一化引号外的 SQL，不能把 'a  b' 与 'a b' 误当成同一查询。
            tokens = re.findall(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|\w+|[^\s]", normalized["sql"])
            normalized["sql"] = " ".join(t if t.startswith(("'", '"')) else t.casefold()
                                         for t in tokens).rstrip(" ;")
        signature = json.dumps(normalized, sort_keys=True, ensure_ascii=False)
        self.history.append((tool_name, signature))
        similar = sum(name == tool_name and (text == signature or (
            tool_name in {"search_docs", "grep_docs"} and self._similar(text, signature)))
            for name, text in self.history)
        if new_evidence_count is not None:
            self.no_progress = self.no_progress + 1 if new_evidence_count == 0 else 0
        return self._decision(similar >= self.repeat_limit, new_evidence_count is not None)

    @staticmethod
    def _similar(first, second):
        """仅对检索词比较相似度，论文范围等其他参数必须完全一致。"""
        left, right = json.loads(first), json.loads(second)
        key = "query" if "query" in left else "pattern"
        a, b = left.pop(key, ""), right.pop(key, "")
        return left == right and bool(a and b) and SequenceMatcher(None, a, b).ratio() >= 0.94

    def record_progress(self, new_evidence_count: int) -> dict | None:
        """执行后更新真实进展；执行前 check 传 None，只判断调用签名。"""
        self.no_progress = self.no_progress + 1 if new_evidence_count == 0 else 0
        return self._decision(False)

    def _decision(self, repeated: bool, check_progress=True) -> dict | None:
        """共享两种触发入口，每次触发只生成一个提醒或停止决策。"""
        if not repeated and (not check_progress or self.no_progress < self.repeat_limit):
            return None
        reason = "重复或近似调用" if repeated else "连续调用没有新增证据"
        if self.nudged:
            return {"action": "force_stop", "reason": reason}
        self.nudged = True
        return {"action": "nudge", "reason": reason,
                "hint": "检测到重复或无进展调用，请立即切换工具（如改用 grep_docs / read_doc_window / query_sql）或直接收敛输出最终结论。"}
