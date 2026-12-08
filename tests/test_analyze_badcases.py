"""归因规则与命令行的离线回归测试；仅使用临时检查点，不调用检索或模型。"""

import json

import pytest

from eval.analyze_badcases import CATEGORIES, analyze, attribute, core_contained, main, markdown_report
from scholar_harness.contracts import EvalPrediction, EvalQuestion


def question(**updates):
    """构造可回答题，按测试场景覆盖边界标签。"""
    return EvalQuestion(**{"qid": "q1", "dataset": "scholar_bench", "split": "dev", "question": "模型得分是多少？",
                          "gold_answers": ["27.9"], "gold_chunk_ids": ["paper#c1"], **updates})


def prediction(**updates):
    """默认已经命中金块但答错，便于独立控制每一条规则。"""
    return EvalPrediction(**{"qid": "q1", "baseline": "b5", "provider": "mock",
                            "answer": "99", "retrieved_chunk_ids": ["paper#c1"], **updates})


@pytest.mark.parametrize("category,q,p", [
    ("false_abstention", question(), prediction(answer="UNANSWERABLE")),
    ("missed_abstention", question(is_unanswerable=True), prediction()),
    ("conflict_missed_or_false_alarm", question(metadata={"has_conflict": True}),
     prediction(metadata={"conflict_detected": False})),
    ("conflict_missed_or_false_alarm", question(metadata={"has_conflict": False}),
     prediction(metadata={"conflict_detected": True})),
    ("sql_error_unhealed", question(), prediction(metadata={"sql_exec_ok": False})),
    ("sql_error_unhealed", question(), prediction(metadata={"trace": [
        {"tool": "query_sql", "result": {"ok": True, "rows": []}}]})),
    ("retrieval_miss", question(), prediction(retrieved_chunk_ids=[])),
    ("verifier_over_prune", question(), prediction(answer="UNANSWERABLE", metadata={
        "verification": {"original_answer": "27.9 [sql:q1]"}})),
    ("verifier_over_prune", question(gold_answers=["correct entity"]), prediction(answer="correct", metadata={
        "verification": {"original_answer": "the correct entity extra words"}})),
    ("format_or_granularity_mismatch", question(), prediction(answer="得分是 27.9 [sql:q1]")),
    ("format_or_granularity_mismatch", question(gold_answers=["Self-CRAG"]),
     prediction(answer="The model is Self-CRAG with extra context.")),
    ("route_or_reasoning_error", question(), prediction()),
])
def test_all_categories(category, q, p):
    assert attribute(q, p)[0] == category


@pytest.mark.parametrize("gold,answer,expected", [
    ("27.9", "127.9", False), ("-27.9", "结果为 27.9", False),
    ("27.9%", "得分 27.9", False), ("27.9", "得分 27.9%", False),
    ("27.9%", "得分为 27.9000%", True), ("York", "Yorkshire", False),
    ("27.9", "得分27.9分", True), ("Self-CRAG", "模型Self-CRAG得分最高", True),
])
def test_core_matching_preserves_number_and_entity_boundaries(gold, answer, expected):
    assert core_contained(answer, gold) == expected


def test_perfect_and_correct_abstention_are_not_badcases():
    assert attribute(question(), prediction(answer="27.9000 [sql:q1]"))[0] is None
    assert attribute(question(is_unanswerable=True), prediction(answer="UNANSWERABLE"))[0] is None
    # 答案 EM 正确但冲突判断错，仍然必须进入错例。
    assert attribute(question(metadata={"has_conflict": True}), prediction(
        answer="27.9", metadata={"conflict_detected": False}))[0] == "conflict_missed_or_false_alarm"


@pytest.mark.parametrize("answer,flag", [("两份材料不一致，存在冲突。", True),
                                       ("The two sources are inconsistent.", True),
                                       ("无冲突，数值一致。", False),
                                       ("No conflict; values are consistent.", False)])
def test_conflict_text_fallback_handles_negation(answer, flag):
    category, audit = attribute(question(metadata={"has_conflict": flag}), prediction(answer=answer))
    assert audit["conflict_detected"] is flag
    assert category != "conflict_missed_or_false_alarm"


def test_observations_exclude_crag_drops_and_prompt_gold_ids():
    dropped = {"tool_name": "search_docs", "arguments": {"chunk_id": "paper#c1"},
               "result_summary": {"hits": [], "filtered_out": [{"chunk_id": "paper#c1"}]}}
    p = prediction(retrieved_chunk_ids=[], metadata={"turn_trace": {"steps": [dropped]}})
    assert attribute(question(), p)[0] == "retrieval_miss"
    dropped["result_summary"]["hits"] = [{"chunk_id": "paper#c1"}]
    p.metadata["turn_trace"]["steps"] = [dropped]
    category, audit = attribute(question(), p)
    assert category == "route_or_reasoning_error"
    assert audit["gold_hits"] == ["paper#c1"]


def test_healed_sql_and_schema_selection_are_not_terminal_failures():
    p = prediction(metadata={"sql_error_count": 1, "sql_self_heal_count": 1, "trace": [
        {"tool": "query_sql", "result": {"ok": False, "error_type": "sql_error"}},
        {"tool": "query_sql", "result": {"ok": True, "rows": [{"score": 27.9}]}},
        {"tool": "query_sql", "purpose": "schema_selection", "result": {"ok": True, "rows": []}}]})
    assert attribute(question(), p)[0] == "route_or_reasoning_error"


def test_appended_conflict_notice_is_not_pruning():
    q = question(gold_answers=["CONFLICT 27.9 28.4"],
                 metadata={"has_conflict": True, "value_a": 27.9, "value_b": 28.4})
    p = prediction(answer="CONFLICT 27.9 28.4\n附加核验说明。", metadata={
        "conflict_detected": True, "verification": {"original_answer": "CONFLICT 27.9 28.4"}})
    assert attribute(q, p)[0] == "format_or_granularity_mismatch"


def save_run(root, q, p, *, nested=True):
    """构造与 run_eval 完全相同的运行清单与预测文件。"""
    root.mkdir(parents=True)
    settings = {"dataset": q.dataset, "split": q.split, "provider": p.provider, "system": p.baseline}
    (root / "run.json").write_text(json.dumps({"settings": settings} if nested else settings))
    (root / "predictions.jsonl").write_text(p.model_dump_json() + "\n", encoding="utf-8")


def test_recursive_single_runs_and_chinese_report(tmp_path):
    q = question()
    data = tmp_path / "data" / "scholar_bench"
    data.mkdir(parents=True)
    (data / "dev.jsonl").write_text(q.model_dump_json() + "\n", encoding="utf-8")
    runs = tmp_path / "runs"
    save_run(runs / "local" / "b5", q, prediction(answer="UNANSWERABLE"))
    save_run(runs / "cloud" / "b1", q, prediction(baseline="b1", answer="27.9"), nested=False)
    result = analyze(runs, tmp_path / "data")
    assert result["run_count"] == 2
    assert sum(row["total"] for row in result["overview"]) == 2
    assert len(result["badcases"]) == 1
    assert analyze(runs / "local" / "b5", tmp_path / "data")["run_count"] == 1
    report, output = tmp_path / "reports" / "分析.md", tmp_path / "badcases.json"
    main(["--runs-dir", str(runs), "--data-dir", str(tmp_path / "data"),
          "--output-json", str(output), "--output-report", str(report)])
    assert json.loads(output.read_text())["distribution"]["false_abstention"] == 1
    text = report.read_text(encoding="utf-8")
    assert "总览" in text and "典型错例剖析" in text and "模型得分是多少" in text
    assert all(key in text for key in CATEGORIES)
    assert "未观察到该类" in text and "50.0%" not in text  # 按系统分别统计，不能混用分母。
    assert "100.0%" in text


def test_boundary_alignment_and_missing_data_fail_loudly(tmp_path):
    q = question(dataset="scholar_bench_conflict", metadata={"has_conflict": True})
    data = tmp_path / "data" / "scholar_bench" / "boundary"
    data.mkdir(parents=True)
    (data / "dev.jsonl").write_text(q.model_dump_json() + "\n")
    save_run(tmp_path / "run", q, prediction())
    assert analyze(tmp_path / "run", tmp_path / "data")["distribution"]["conflict_missed_or_false_alarm"] == 1
    with pytest.raises(FileNotFoundError, match="predictions.jsonl"):
        analyze(tmp_path / "missing", tmp_path / "data")
    (tmp_path / "run" / "predictions.jsonl").write_text(prediction().model_copy(update={"qid": "missing"}).model_dump_json())
    with pytest.raises(KeyError, match="missing"):
        analyze(tmp_path / "run", tmp_path / "data")


def test_zero_badcases_report(tmp_path):
    result = {"runs_dir": "r", "data_dir": "d", "run_count": 1,
              "overview": [{"provider": "mock", "system": "b5", "total": 1, "badcases": 0}],
              "distribution": dict.fromkeys(CATEGORIES, 0), "badcases": []}
    assert "0.0%" in markdown_report(result)
