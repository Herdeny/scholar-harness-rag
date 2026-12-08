"""Whitelist, OS-level read-only isolation and SQL repair diagnostics."""

import sqlite3
import time

import pytest

from scholar_harness.db import ReadOnlySQLiteRunner, validate_readonly_sql


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "evidence ? #.sqlite3"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE papers (paper_id TEXT PRIMARY KEY, title TEXT, score REAL)")
        conn.executemany("INSERT INTO papers VALUES (?, ?, ?)", [("p1", "Transformer", 90), ("p2", "RAG", 85), ("p3", "Agent", 80)])
        conn.execute("CREATE TABLE metrics (paper_id TEXT, metric TEXT, value REAL)")
        conn.execute("INSERT INTO metrics VALUES ('p1', 'F1', 0.9)")
    return path


@pytest.mark.parametrize("sql", [
    "", "-- just a comment", "DROP TABLE papers", "INSERT INTO papers VALUES ('x','x',1)",
    "UPDATE papers SET score=0", "DELETE FROM papers", "PRAGMA table_info(papers)",
    "ATTACH DATABASE '/tmp/other' AS other", "SELECT 1; DROP TABLE papers", "SELECT 1; SELECT 2", "SELECT 1;;",
    "/* looks safe */ UPDATE papers SET score=0", "WITH x AS (SELECT 1) DELETE FROM papers",
    "SELECT load_extension('x')", 'SELECT "load_extension"(\'x\')',
    "EXPLAIN DELETE FROM papers", "WITH x AS (VALUES (1)) VALUES (2)",
    "SELECT 1 /* unterminated", "SELECT 'unterminated",
])
def test_forbidden_sql(database, sql):
    result = ReadOnlySQLiteRunner(database).query_sql(sql)
    assert not result.ok and result.error_type == "forbidden_sql"
    assert result.diagnostic_hint


@pytest.mark.parametrize("sql", [
    "SELECT 1", "-- hello\nSELECT 1; -- trailing comment", "SELECT 'DROP; -- PRAGMA' AS text",
    "SELECT 'it''s /* safe */' AS text", "/* comment */ WITH x AS (SELECT 1 AS n) SELECT n FROM x;",
    "EXPLAIN QUERY PLAN SELECT * FROM papers", "SELECT title FROM papers WHERE title='Transformer'",
])
def test_readonly_whitelist_allows_literals_and_comments(database, sql):
    assert validate_readonly_sql(sql)
    assert ReadOnlySQLiteRunner(database).query_sql(sql).ok


def test_mode_ro_and_query_only_are_independent_backstops(database):
    runner = ReadOnlySQLiteRunner(database)
    with runner._connect() as conn:
        assert conn.execute("PRAGMA query_only").fetchone()[0] == 1
        conn.execute("PRAGMA query_only=OFF")
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("INSERT INTO papers VALUES ('x','x',0)")
    with runner._connect(authorize=True) as conn:
        with pytest.raises(sqlite3.DatabaseError, match="authorized"):
            conn.execute("DELETE FROM papers")
    assert runner.query_sql("SELECT COUNT(*) AS n FROM papers").rows == [{"n": 3}]


def test_schema_details_and_limit(database):
    runner = ReadOnlySQLiteRunner(database, max_rows=2)
    schemas = runner.inspect_schema(["papers"])
    assert len(schemas) == 1
    assert schemas[0].table_name == "papers" and schemas[0].row_count == 3
    assert schemas[0].columns[0].primary_key
    assert schemas[0].columns[2].type == "REAL"
    assert len(schemas[0].sample_rows) == 2
    assert "CREATE TABLE" in schemas[0].create_sql
    result = runner.query_sql("SELECT * FROM papers ORDER BY score DESC")
    assert result.ok and result.truncated and result.row_count == 2
    assert result.columns == ["paper_id", "title", "score"]
    exact = runner.query_sql("SELECT * FROM papers LIMIT 2")
    assert not exact.truncated


@pytest.mark.parametrize("sql,context", [
    ("SELECT missing_column FROM papers", "papers"),
    ("SELECT * FROM papres", "papers"),
    ("SELECT * FROM totally_absent", "metrics"),
    ("SELECT FROM papers", "papers"),
])
def test_sql_errors_attach_schema_and_examples(database, sql, context):
    result = ReadOnlySQLiteRunner(database).query_sql(sql)
    assert not result.ok and result.error_type == "sql_error"
    assert context in [s.table_name for s in result.schema_context]
    assert all(s.sample_rows for s in result.schema_context)
    assert result.error_message and "Rewrite" in result.diagnostic_hint
    assert result.latency_ms > 0


def test_empty_result_samples_explain_case_mismatch(database):
    result = ReadOnlySQLiteRunner(database).query_sql("SELECT title FROM papers WHERE title='transformer'")
    assert result.ok and result.row_count == 0
    assert "Empty result" in result.diagnostic_hint
    assert "Transformer" in result.diagnostic_hint
    assert result.schema_context[0].table_name == "papers"


def test_diagnostic_inspection_failure_still_returns_structured_error(database, monkeypatch):
    runner = ReadOnlySQLiteRunner(database)
    def unavailable(sql):
        raise sqlite3.OperationalError("interrupted")
    monkeypatch.setattr(runner, "_context", unavailable)
    result = runner.query_sql("SELECT absent FROM papers")
    assert not result.ok and result.error_type == "sql_error"
    assert "Schema inspection was unavailable" in result.diagnostic_hint


def test_runaway_cross_join_aborts(database):
    runner = ReadOnlySQLiteRunner(database, timeout_sec=0.02)
    query = "WITH RECURSIVE nums(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM nums WHERE n<1000000) SELECT SUM(a.n*b.n) FROM nums a CROSS JOIN nums b"
    started = time.monotonic()
    result = runner.query_sql(query)
    assert not result.ok and result.error_type == "timeout"
    assert "time limit" in result.diagnostic_hint
    assert time.monotonic() - started < 1


def test_authorizer_blocks_sqlite_pragma_functions(database):
    result = ReadOnlySQLiteRunner(database).query_sql("SELECT * FROM pragma_table_info('papers')")
    assert not result.ok and result.error_type == "sql_error"


def test_nonexistent_database_rejected_without_creation(tmp_path):
    path = tmp_path / "missing.sqlite3"
    with pytest.raises(FileNotFoundError):
        ReadOnlySQLiteRunner(path)
    assert not path.exists()


@pytest.mark.parametrize("max_chars", [120, 8])
def test_schema_truncates_only_long_sample_strings(tmp_path, max_chars):
    """长摘要仅在结构样例中缩短，真实查询及字段类型、DDL 都不受影响。"""
    path = tmp_path / "long.sqlite3"
    long_text = "科研摘要" * 500
    exact_text = "a" * max_chars
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE papers (abstract TEXT, title TEXT, score REAL, missing TEXT, exact TEXT)")
        conn.execute("INSERT INTO papers VALUES (?, 'RAG', 91.5, NULL, ?)", (long_text, exact_text))
    runner = ReadOnlySQLiteRunner(path)
    schema = (runner.inspect_schema()[0] if max_chars == 120 else
              runner.inspect_schema(max_cell_chars=max_chars)[0])
    assert schema.sample_rows == [{"abstract": long_text[:max_chars] + "...", "title": "RAG",
                                   "score": 91.5, "missing": None, "exact": exact_text}]
    assert [(c.name, c.type) for c in schema.columns] == [
        ("abstract", "TEXT"), ("title", "TEXT"), ("score", "REAL"), ("missing", "TEXT"), ("exact", "TEXT")]
    assert "abstract TEXT" in schema.create_sql and schema.row_count == 1
    assert runner.query_sql("SELECT abstract FROM papers").rows == [{"abstract": long_text}]
    error = runner.query_sql("SELECT absent FROM papers")
    assert error.schema_context[0].sample_rows[0]["abstract"] == long_text[:120] + "..."
    assert runner.inspect_schema(sample_rows=0)[0].sample_rows == []
