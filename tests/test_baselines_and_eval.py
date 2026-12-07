"""Real dense/SQLite execution with guarded, cached offline generation."""

import json
import sqlite3

import numpy as np
import pytest

from scholar_harness.baselines import B1NaiveVectorRAG, B2PureTextToSQL
from scholar_harness.contracts import EvalQuestion
from scholar_harness.db import ReadOnlySQLiteRunner
from scholar_harness.llm import CostOffPeakGuard, LLMDiskCache, UnifiedLLMClient


def question(**fields):
    return EvalQuestion(**{"qid": "q1", "dataset": "scholar_bench", "split": "dev",
        "question": "How many models?", "gold_answers": ["2"], **fields})


def client_at(path, answers):
    return UnifiedLLMClient("mock", scripted_responses=answers,
        cache=LLMDiskCache(path / "cache.sqlite3"),
        guard=CostOffPeakGuard(ledger_path=path / "ledger.jsonl"))


@pytest.fixture
def runner(tmp_path):
    path = tmp_path / "test.sqlite"
    with sqlite3.connect(path) as conn:
        conn.executescript("CREATE TABLE models(name TEXT, score REAL); "
            "INSERT INTO models VALUES ('Alpha', 91.5), ('Beta', 80.0); "
            "CREATE TABLE wiki_other(row_idx INTEGER, country TEXT); "
            "CREATE TABLE wiki_planets(row_idx INTEGER, planet TEXT); "
            "INSERT INTO wiki_planets VALUES (0, 'Earth'); "
            "CREATE TABLE tables_meta(table_id TEXT, sql_table_name TEXT, "
            "title TEXT, section_title TEXT, headers_json TEXT);")
        conn.executemany("INSERT INTO tables_meta VALUES (?,?,?,?,?)", [
            ("other", "wiki_other", "Country populations", "", '["country"]'),
            ("planets", "wiki_planets", "Solar planets", "", '["planet"]')])
    return ReadOnlySQLiteRunner(path)


class Encoder:
    cache_key = "b1-offline-test"

    def encode(self, texts):
        return np.array([[1, float("models" in t.lower())] for t in texts], dtype=np.float32)


def test_b1_flattened_dense_top5_no_sparse_or_rerank(tmp_path, monkeypatch):
    chunks = [{"chunk_id": f"c{i}", "paper_id": "paper", "text": "Models score 91.5",
               "table_id": "models"} for i in range(7)]
    (tmp_path / "flattened_chunks.jsonl").write_text(
        "\n".join(map(json.dumps, chunks)) + "\n", encoding="utf-8")
    client = client_at(tmp_path, ["91.5 [doc:c0]"])
    system = B1NaiveVectorRAG.from_data(tmp_path, client, encoder=Encoder())
    def forbidden(*args, **kwargs):
        pytest.fail("B1 must never use sparse retrieval or reranking")
    monkeypatch.setattr(system.retrieval.sparse, "search", forbidden)
    monkeypatch.setattr(system.retrieval.reranker, "score", forbidden)
    result = system.predict(question())
    assert result.answer == "91.5 [doc:c0]" and result.citations == ["[doc:c0]"]
    assert result.retrieved_chunk_ids == [f"c{i}" for i in range(5)]
    assert result.retrieved_doc_ids == ["paper"] * 5
    assert result.prompt_tokens > 0 and result.completion_tokens > 0
    assert result.latency_ms > 0 and result.cost_rmb == 0
    assert result.metadata["trace"][0]["arguments"]["mode"] == "dense_only"
    replay = system.predict(question())
    assert replay.metadata["trace"][-1]["cached"]


def test_b1_empty_evidence_abstains(tmp_path):
    (tmp_path / "flattened_chunks.jsonl").write_text("")
    result = B1NaiveVectorRAG.from_data(tmp_path, client_at(tmp_path, ["UNANSWERABLE"]),
                                      encoder=Encoder()).predict(question())
    assert result.is_unanswerable and result.retrieved_chunk_ids == []


def test_b2_single_query_and_row_only_synthesis(tmp_path, runner):
    result = B2PureTextToSQL(runner, client_at(tmp_path, [
        "```sql\nSELECT COUNT(*) AS n FROM models\n```", "2 [sql:q1]"])).predict(question())
    assert result.answer == "2 [sql:q1]" and result.retrieved_chunk_ids == []
    assert result.metadata["sql_first_pass_ok"] and result.metadata["sql_exec_ok"]
    calls = [t for t in result.metadata["trace"] if t["tool"] == "llm"]
    assert len(calls) == 2
    first, second = [json.loads(t["messages"][-1]["content"]) for t in calls]
    assert len(first["schemas"]) == 4  # All Scholar-Bench tables are visible.
    assert second == {"question": "How many models?", "rows": [{"n": 2}], "truncated": False}
    assert all("evidence" not in body for body in (first, second))


@pytest.mark.parametrize("scope,expected", [("auto", "wiki_planets"), ("oracle_table", "wiki_other")])
def test_b2_hybridqa_schema_candidates(tmp_path, runner, scope, expected):
    client = client_at(tmp_path, [f'SELECT COUNT(*) AS n FROM "{expected}"', "1 [sql:q1]"])
    system = B2PureTextToSQL(runner, client, table_scope=scope, candidate_tables=1)
    result = system.predict(question(dataset="hybridqa", question="Which planet?", gold_table_ids=["other"]))
    assert result.metadata["selected_tables"] == [expected]
    assert result.metadata["sql_exec_ok"]
    assert result.metadata["trace"][0]["purpose"] == "schema_selection"


@pytest.mark.parametrize("sql", ["DELETE FROM models", "EXPLAIN QUERY PLAN SELECT * FROM models",
                               "SELECT * FROM missing", "SELECT * FROM models WHERE 0"])
def test_b2_unsupported_or_failed_query_abstains(tmp_path, runner, sql):
    result = B2PureTextToSQL(runner, client_at(tmp_path, [sql])).predict(question())
    assert result.is_unanswerable
    assert len([t for t in result.metadata["trace"] if t["tool"] == "llm"]) == 1
    assert runner.query_sql("SELECT COUNT(*) AS n FROM models").rows == [{"n": 2}]


@pytest.mark.parametrize("repair,ok", [("SELECT COUNT(*) AS n FROM models", True),
                                     ("EXPLAIN QUERY PLAN SELECT * FROM models", False)])
def test_b2_optional_retry_is_separate_and_readonly(tmp_path, runner, repair, ok):
    result = B2PureTextToSQL(runner, client_at(tmp_path, ["SELECT typo FROM models", repair,
                              "2 [sql:q1]"]), syntax_retry=True).predict(question())
    assert result.metadata["sql_first_pass_ok"] is False
    assert result.metadata["sql_exec_ok"] is ok
    assert len([t for t in result.metadata["trace"] if t.get("purpose") == "retry"]) == 1


def test_hybridqa_oracle_without_gold_ids_exposes_no_tables(tmp_path, runner):
    system = B2PureTextToSQL(runner, client_at(tmp_path, []), table_scope="oracle_table")
    assert system.select_schemas(question(dataset="hybridqa"), []) == []
