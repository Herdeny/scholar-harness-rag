"""Process-safe, connection-per-operation SQLite response cache."""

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
    def __init__(self, path: str | Path = ".llm_cache/responses.sqlite3"):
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
        normalized = dict(zip(KEY_FIELDS, (provider, model, messages, tools, tool_choice,
                                          float(temperature), max_tokens, response_format, seed)))
        payload = json.dumps(normalized, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT response, usage, model, created_at FROM responses WHERE cache_key = ?", (key,)).fetchone()
        if row is None:
            return None
        return {"response": json.loads(row[0]), "usage": json.loads(row[1]), "model": row[2], "timestamp": row[3]}

    def put(self, key: str, response: dict[str, Any], usage: dict[str, Any] | None = None,
            model: str = "") -> None:
        with self._connect() as conn:
            conn.execute("INSERT OR REPLACE INTO responses VALUES (?, ?, ?, ?, ?)", (
                key, json.dumps(response, ensure_ascii=False, allow_nan=False),
                json.dumps(usage or {}, allow_nan=False), model,
                datetime.now(timezone.utc).isoformat(),
            ))
