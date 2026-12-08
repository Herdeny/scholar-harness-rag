"""只读 SQLite 执行器：SQL 白名单、底层授权、超时/行数限制与自愈诊断。"""

import difflib
import re
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from scholar_harness.contracts import SQLColumnInfo, SQLQueryResult, SQLTableSchema

_QUOTED = re.compile(r"--[^\r\n]*|/\*[\s\S]*?\*/|'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|`(?:``|[^`])*`|\[[^\]]*\]")
_FORBIDDEN = re.compile(r"\b(INSERT|UPDATE|DELETE|REPLACE|CREATE|ALTER|DROP|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|LOAD_EXTENSION)\b", re.I)


def _scrub(sql: str) -> str:
    """移除完整注释和字符串字面量，保留带引号标识符中的单词供关键字检查。"""
    def replace(match):
        """忽略文本内容中的分号与关键字，标识符仅保留单词，避免误认语句分隔符。"""
        token = match.group()
        if token.startswith(("--", "/*", "'")):
            return " "
        # 带引号的列名仍参与危险关键字检查，但其中的标点不能被误认为语句分隔符。
        return " " + re.sub(r"[^\w]", " ", token[1:-1]) + " "
    return _QUOTED.sub(replace, sql)


def validate_readonly_sql(sql: str, *, allow_explain: bool = True) -> bool:
    """只放行单条 SELECT、WITH ... SELECT 及可选的查询计划；其余抛出 ValueError。

    先清理字面量/注释，再检查未闭合片段、多语句、危险关键字及语句前缀。"""
    clean = _scrub(sql).strip()
    if not clean or "\x00" in clean or any(mark in clean for mark in ("'", '"', "`", "/*")):
        raise ValueError("Empty SQL or unterminated SQL literal/comment")
    if clean.endswith(";"):
        clean = clean[:-1].rstrip()
    if ";" in clean:
        raise ValueError("Only one SQL statement is allowed")
    if _FORBIDDEN.search(clean):
        raise ValueError("Write, DDL and administrative SQL are forbidden")
    prefix = r"^(SELECT\b|WITH\b)" if not allow_explain else r"^(SELECT\b|WITH\b|EXPLAIN\s+QUERY\s+PLAN\s+SELECT\b)"
    if not re.match(prefix, clean, re.I) or not re.search(r"\bSELECT\b", clean, re.I):
        raise ValueError("Only SELECT, WITH ... SELECT and EXPLAIN QUERY PLAN SELECT are allowed")
    return True


def _quote(name: str) -> str:
    """转义标识符内部的双引号，用于内部生成的表名和结构查询。"""
    return '"' + name.replace('"', '""') + '"'


def _authorize(action, arg1, arg2, database, trigger):
    """在 SQLite 执行层仅允许读取、SELECT、普通函数与递归查询，并禁止加载扩展。"""
    if action == sqlite3.SQLITE_FUNCTION and str(arg2).lower() == "load_extension":
        return sqlite3.SQLITE_DENY
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
    return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY


class ReadOnlySQLiteRunner:
    """围绕已有数据库执行有界只读查询，将错误和空结果变成模型可用的修复线索。"""
    def __init__(self, db_path: str | Path, max_rows: int = 200, timeout_sec: float = 5.0):
        """解析已有数据库的绝对路径，以 mode=ro URI 固定只读打开方式。"""
        self.db_path = Path(db_path).resolve(strict=True)
        if not self.db_path.is_file():
            raise ValueError("db_path must be an existing database file")
        self.max_rows = max_rows
        self.timeout_sec = timeout_sec
        self.uri = self.db_path.as_uri() + "?mode=ro"

    @contextmanager
    def _connect(self, *, authorize: bool = False):
        """建立独立只读连接；进度回调定期检查截止时间，可额外启用执行层授权。"""
        conn = sqlite3.connect(self.uri, uri=True, timeout=self.timeout_sec)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")
        deadline = time.monotonic() + self.timeout_sec
        # 每执行约 1000 条虚拟机指令检查一次时间，超限返回非零使 SQLite 中断。
        conn.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        if authorize:
            conn.set_authorizer(_authorize)
        try:
            yield conn
        finally:
            conn.close()

    def inspect_schema(self, table_names: list[str] | None = None, sample_rows: int = 2,
                       max_cell_chars: int = 120) -> list[SQLTableSchema]:
        """读取表结构与样例；长文本只保留格式示例，避免摘要或正文挤占模型上下文。"""
        schemas = []
        with self._connect() as conn:
            tables = conn.execute("SELECT name, sql FROM sqlite_schema WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name").fetchall()
            for table in tables:
                name = table["name"]
                if table_names is not None and name not in table_names:
                    continue
                columns = [SQLColumnInfo(name=c["name"], type=c["type"], not_null=bool(c["notnull"]),
                                         primary_key=bool(c["pk"]), default_value=c["dflt_value"])
                           for c in conn.execute(f"PRAGMA table_info({_quote(name)})")]
                samples = conn.execute(f"SELECT * FROM {_quote(name)} LIMIT ?", (min(max(sample_rows, 0), self.max_rows),)).fetchall()
                # 仅缩短样例中的长字符串；列定义、数值、空值和实际查询结果保持原样。
                sample_dicts = [{key: value[:max_cell_chars] + "..."
                                 if isinstance(value, str) and len(value) > max_cell_chars else value
                                 for key, value in dict(row).items()} for row in samples]
                count = conn.execute(f"SELECT COUNT(*) FROM {_quote(name)}").fetchone()[0]
                schemas.append(SQLTableSchema(table_name=name, columns=columns, row_count=count,
                                               create_sql=table["sql"] or "", sample_rows=sample_dicts))
        return schemas

    def _context(self, sql: str) -> list[SQLTableSchema]:
        # 先读表名，再只取查询涉及的表或拼写近似的表，减少自愈上下文。
        """优先找查询引用的表，再找相近表名；都未匹配时返回全部表结构供修复。"""
        with self._connect() as conn:
            names = [r[0] for r in conn.execute("SELECT name FROM sqlite_schema WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        words = re.findall(r"\w+", _scrub(sql).lower())
        selected = [name for name in names if name.lower() in words]
        if not selected:
            for word in words:
                selected.extend(difflib.get_close_matches(word, names, n=1, cutoff=0.7))
        return self.inspect_schema(selected or None)

    def query_sql(self, sql: str) -> SQLQueryResult:
        """校验后执行查询；错误或空结果附诊断，但 SQL 重写由调用方决定。

        多读一行判断截断，只向上层返回 max_rows 行；SQLite 异常转为结构化结果。"""
        started = time.monotonic()
        result = SQLQueryResult(ok=False, sql=sql)
        try:
            validate_readonly_sql(sql)
        except ValueError as exc:
            result.error_type = "forbidden_sql"
            result.error_message = str(exc)
            result.diagnostic_hint = "Use a single read-only SELECT or WITH ... SELECT statement."
            result.latency_ms = (time.monotonic() - started) * 1000
            return result
        try:
            with self._connect(authorize=True) as conn:
                cursor = conn.execute(sql)
                # 多取一行只用于判断是否截断，避免把无界结果全部载入内存。
                rows = cursor.fetchmany(self.max_rows + 1)
                result.columns = [c[0] for c in cursor.description or []]
                result.rows = [dict(row) for row in rows[:self.max_rows]]
                result.row_count = len(result.rows)
                result.truncated = len(rows) > self.max_rows
                result.ok = True
            # 空结果仍是执行成功；附字段样例帮助上层调整大小写、单位和筛选值。
            if not result.rows:
                result.schema_context = self._context(sql)
                samples = {s.table_name: s.sample_rows for s in result.schema_context}
                result.diagnostic_hint = f"Empty result set. Check filter spelling, case, units and value formats against column samples: {samples}"
        except sqlite3.Error as exc:
            result.ok = False
            result.error_message = str(exc)
            result.error_type = "timeout" if "interrupted" in str(exc).lower() or "locked" in str(exc).lower() else "sql_error"
            if result.error_type == "timeout":
                result.diagnostic_hint = "Query exceeded the time limit. Restrict joins, add selective filters, or use a smaller aggregation."
            else:
                result.diagnostic_hint = "Rewrite using the attached table/column names and sample value formats; qualify ambiguous columns and check JOIN keys."
                try:
                    result.schema_context = self._context(sql)
                except sqlite3.Error:
                    result.diagnostic_hint = "Schema inspection was unavailable. Retry inspect_schema with explicit table names, then rewrite the query."
        result.latency_ms = (time.monotonic() - started) * 1000
        return result
