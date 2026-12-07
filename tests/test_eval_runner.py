"""Crash/resume, run identity, and public CLI smoke coverage."""

import json
from types import SimpleNamespace

import pytest

from eval.checkpoint import load_predictions, prepare_run
from eval.run_eval import main, run_evaluation
from scholar_harness.config import ScholarConfig
from scholar_harness.contracts import EvalPrediction, EvalQuestion
from scholar_harness.llm import CostOffPeakGuard, LLMDiskCache, UnifiedLLMClient


def client_at(path):
    return UnifiedLLMClient("mock", scripted_responses=["answer", "answer"],
        cache=LLMDiskCache(path / "cache.sqlite3"),
        guard=CostOffPeakGuard(ledger_path=path / "ledger.jsonl"))


def questions():
    return [EvalQuestion(qid=f"q{i}", dataset="scholar_bench", split="dev", question=f"Question {i}",
                         gold_answers=["answer"]) for i in range(2)]


def test_resume_skips_committed_qids_and_repairs_torn_writes(tmp_path):
    client = client_at(tmp_path)
    output, calls = tmp_path / "run", []
    def predict(q):
        calls.append(q.qid)
        if q.qid == "q1":
            raise RuntimeError("simulated interruption")
        answer = client.chat([{"role": "user", "content": q.question}])
        return EvalPrediction(qid=q.qid, answer=answer.content, metadata={"trace": [{"tool": "llm"}]})
    system = SimpleNamespace(client=client, predict=predict)
    with pytest.raises(RuntimeError, match="interruption"):
        run_evaluation(questions(), system, output, manifest={"system": "test"})
    guard_id = client.guard.run_id
    client.guard.reserve("deepseek_api", "deepseek-chat", 1, 1, allow_peak=True)
    with (output / "predictions.jsonl").open("ab") as handle:
        handle.write(b'{"qid": "torn')
    (output / "traces.jsonl").write_text('{"qid": "orphan"}\n{"torn":')
    restarted = client_at(tmp_path)
    def resumed_predict(q):
        assert q.qid == "q1"
        calls.append(q.qid)
        return EvalPrediction(qid=q.qid, answer="answer", metadata={"trace": [{"tool": "resumed"}]})
    summary = run_evaluation(questions(), SimpleNamespace(client=restarted, predict=resumed_predict),
                             output, manifest={"system": "test"})
    assert restarted.guard.run_id == guard_id
    assert restarted.guard.snapshot().reserved_rmb > 0  # Uncertain pre-crash spend stays reserved.
    assert restarted.guard.snapshot().run_rmb > 0
    assert calls == ["q0", "q1", "q1"]
    assert summary["n"] == 2 and summary["exact_match"] == 1
    traces = [json.loads(line) for line in (output / "traces.jsonl").read_text().splitlines()]
    assert [t["qid"] for t in traces] == ["q0", "q1"]
    assert len(load_predictions(output / "predictions.jsonl")) == 2
    run_evaluation(questions(), SimpleNamespace(client=restarted, predict=lambda q: pytest.fail("replayed")),
                   output, manifest={"system": "test"})
    assert json.loads((output / "summary.json").read_text())["n"] == 2
    assert "| exact_match | 1 |" in (output / "summary.md").read_text()


def test_resume_rejects_changed_run_settings_and_missing_manifest(tmp_path):
    client = client_at(tmp_path)
    prepare_run(tmp_path / "run", {"system": "b1"}, client)
    with pytest.raises(ValueError, match="settings differ"):
        prepare_run(tmp_path / "run", {"system": "b2"}, client)
    (tmp_path / "predictions.jsonl").write_text("")
    with pytest.raises(ValueError, match="no run.json"):
        prepare_run(tmp_path, {}, client)


@pytest.mark.parametrize("contents", ['{"invalid":true}\n',
    '{"qid":"same"}\n{"qid":"same"}\n'])
def test_resume_rejects_complete_corrupt_or_duplicate_records(tmp_path, contents):
    path = tmp_path / "predictions.jsonl"
    path.write_text(contents)
    with pytest.raises(ValueError):
        load_predictions(path)


def test_runner_rejects_duplicate_input_questions(tmp_path):
    system = SimpleNamespace(client=client_at(tmp_path), predict=lambda q: pytest.fail("duplicate input"))
    with pytest.raises(ValueError, match="unique"):
        run_evaluation([questions()[0]] * 2, system, tmp_path / "run", manifest={})


def test_cli_b2_incremental_limit_resume_with_real_sqlite(tmp_path):
    import sqlite3

    directory = tmp_path / "scholar_bench"
    directory.mkdir()
    with sqlite3.connect(directory / "scholar_bench.sqlite") as conn:
        conn.execute("CREATE TABLE models(name TEXT)")
        conn.execute("INSERT INTO models VALUES ('Alpha')")
    qs = [q.model_copy(update={"question": "How many models?", "gold_answers": ["1"]}) for q in questions()]
    (directory / "dev_smoke_20.jsonl").write_text("\n".join(q.model_dump_json() for q in qs) + "\n")
    config = ScholarConfig()
    config.llm.cache_path = str(tmp_path / "cache.sqlite3")
    config.llm.ledger_path = str(tmp_path / "ledger.jsonl")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(config.model_dump_json())
    args = ["--system", "b2", "--dataset", "scholar_bench", "--provider", "mock",
            "--data-dir", str(tmp_path), "--output-dir", str(tmp_path / "run"), "--config", str(config_path)]
    assert main([*args, "--limit", "1"])["n"] == 1
    summary = main([*args, "--limit", "2"])
    assert summary["n"] == 2 and summary["exact_match"] == summary["sql_exec_success_rate"] == 1
    assert summary["total_cost_rmb"] == 0
    assert len(load_predictions(tmp_path / "run" / "predictions.jsonl")) == 2


@pytest.mark.parametrize("extra,error", [(["--max-budget-rmb", "5.1"], "at most 5"),
    (["--max-budget-rmb", "0"], "greater than 0"), (["--limit", "0"], "positive"),
    (["--dataset", "qasper"], "not applicable")])
def test_cli_rejects_unsafe_budget_or_inapplicable_dataset(extra, error):
    with pytest.raises(ValueError, match=error):
        main(["--system", "b2", "--dataset", "scholar_bench", *extra])
