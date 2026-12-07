"""用 SQLite WAL 持久化模型响应；每次操作独立连接，支持线程与进程并发读写。"""

import fcntl
import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

KEY_FIELDS = ("provider", "model", "messages", "tools", "tool_choice", "temperature",
              "max_tokens", "response_format", "seed")


class LLMDiskCache:
    """将规范化请求的 SHA256 映射到响应、原始用量、模型和写入时间。"""
    def __init__(self, path: str | Path = ".llm_cache/responses.sqlite3"):
        """创建缓存目录与表；仅初始化 WAL 时持有跨进程文件锁。"""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # 初始化切换 WAL 时 SQLite 可能立即报锁冲突；用文件锁串行化此步骤。
        # 正常 get/put 仍使用独立连接，通过 WAL 并发读写。
        with self.path.with_name(self.path.name + ".init.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            with self._connect() as conn:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("""CREATE TABLE IF NOT EXISTS responses (
                    cache_key TEXT PRIMARY KEY, response TEXT NOT NULL,
                    usage TEXT NOT NULL, model TEXT NOT NULL, created_at TEXT NOT NULL
                )""")

    @contextmanager
    def _connect(self):
        """在单次操作内提交或回滚事务，退出时关闭连接，避免跨线程共享连接。"""
        conn = sqlite3.connect(self.path, timeout=30.0)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @staticmethod
    def make_key(provider: str, model: str, messages: list[dict[str, Any]],
                 tools: Any = None, tool_choice: Any = None, temperature: float = 0.0,
                 max_tokens: int = 2048, response_format: Any = None, seed: int | None = None) -> str:
        """排序 JSON 字典键并统一温度为浮点数，再对所有影响生成的字段做摘要。

        消息列表顺序保持不变；工具、输出格式、随机种子不同的请求不会误用同一缓存。"""
        # 只规范字典键和温度类型；消息/工具列表顺序属于请求内容，必须保留。
        normalized = dict(zip(KEY_FIELDS, (provider, model, messages, tools, tool_choice,
                                          float(temperature), max_tokens, response_format, seed)))
        payload = json.dumps(normalized, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        """按键读取并还原 JSON；未命中返回 None，交给客户端执行真实调用。"""
        with self._connect() as conn:
            row = conn.execute("SELECT response, usage, model, created_at FROM responses WHERE cache_key = ?", (key,)).fetchone()
        if row is None:
            return None
        return {"response": json.loads(row[0]), "usage": json.loads(row[1]), "model": row[2], "timestamp": row[3]}

    def put(self, key: str, response: dict[str, Any], usage: dict[str, Any] | None = None,
            model: str = "") -> None:
        """原子写入或替换完整响应及用量，支持后续断点续跑直接回放。"""
        with self._connect() as conn:
            conn.execute("INSERT OR REPLACE INTO responses VALUES (?, ?, ?, ?, ?)", (
                key, json.dumps(response, ensure_ascii=False, allow_nan=False),
                json.dumps(usage or {}, allow_nan=False), model,
                datetime.now(timezone.utc).isoformat(),
            ))
