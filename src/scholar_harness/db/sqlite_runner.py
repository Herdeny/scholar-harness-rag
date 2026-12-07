"""Read-only SQL execution with bounded results and repair context."""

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
    def replace(match):
        token = match.group()
        if token.startswith(("--", "/*", "'")):
            return " "
        # Quoted identifiers still participate in keyword checks, but their
        # punctuation must not be mistaken for statement delimiters.
        return " " + re.sub(r"[^\w]", " ", token[1:-1]) + " "
    return _QUOTED.sub(replace, sql)


def validate_readonly_sql(sql: str, *, allow_explain: bool = True) -> bool:
    """Raise ValueError for SQL outside the deterministic SELECT whitelist."""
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
    return '"' + name.replace('"', '""') + '"'


def _authorize(action, arg1, arg2, database, trigger):
    if action == sqlite3.SQLITE_FUNCTION and str(arg2).lower() == "load_extension":
        return sqlite3.SQLITE_DENY
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
    return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY


class ReadOnlySQLiteRunner:
    def __init__(self, db_path: str | Path, max_rows: int = 200, timeout_sec: float = 5.0):
        self.db_path = Path(db_path).resolve(strict=True)
        if not self.db_path.is_file():
            raise ValueError("db_path must be an existing database file")
        if max_rows <= 0 or timeout_sec <= 0:
            raise ValueError("Result limit and timeout must be positive")
        self.max_rows = max_rows
        self.timeout_sec = timeout_sec
        self.uri = self.db_path.as_uri() + "?mode=ro"

    @contextmanager
    def _connect(self, *, authorize: bool = False):
        conn = sqlite3.connect(self.uri, uri=True, timeout=self.timeout_sec)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")
        deadline = time.monotonic() + self.timeout_sec
        conn.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        if authorize:
            conn.set_authorizer(_authorize)
        try:
            yield conn
        finally:
            conn.close()

    def inspect_schema(self, table_names: list[str] | None = None, sample_rows: int = 2) -> list[SQLTableSchema]:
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
                count = conn.execute(f"SELECT COUNT(*) FROM {_quote(name)}").fetchone()[0]
                schemas.append(SQLTableSchema(table_name=name, columns=columns, row_count=count,
                                               create_sql=table["sql"] or "", sample_rows=[dict(r) for r in samples]))
        return schemas

    def _context(self, sql: str) -> list[SQLTableSchema]:
        # Read table names first; inspect only referenced or close matches.
        with self._connect() as conn:
            names = [r[0] for r in conn.execute("SELECT name FROM sqlite_schema WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        words = re.findall(r"\w+", _scrub(sql).lower())
        selected = [name for name in names if name.lower() in words]
        if not selected:
            for word in words:
                selected.extend(difflib.get_close_matches(word, names, n=1, cutoff=0.7))
        return self.inspect_schema(selected or None)

    def query_sql(self, sql: str) -> SQLQueryResult:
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
                rows = cursor.fetchmany(self.max_rows + 1)
                result.columns = [c[0] for c in cursor.description or []]
                result.rows = [dict(row) for row in rows[:self.max_rows]]
                result.row_count = len(result.rows)
                result.truncated = len(rows) > self.max_rows
                result.ok = True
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
