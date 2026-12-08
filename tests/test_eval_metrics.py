"""Metric edge cases and denominator/accounting checks."""

import pytest

from eval.metrics import (
    abstention_scores,
    citation_precision,
    conflict_detection_f1,
    exact_match,
    is_unanswerable_text,
    markdown_summary,
    normalize_answer,
    numeric_match,
    percentile,
    recall_at_k,
    sentence_faithfulness,
    summarize,
    token_f1,
)
from scholar_harness.contracts import EvalPrediction, EvalQuestion


@pytest.mark.parametrize("answer,gold,score", [
    ("The Alpha! [doc:c1]", "alpha", 1), ("An apple", "apple", 1),
    ("  A   blue sky. ", "blue sky", 1), ("", "", 1), ("yes", "no", 0),
    ("91.50001 [sql:q1]", "91.5", 1), ("1,000", "1000.0", 1),
    ("-1.0", "1.0", 0), ("1.0", "10", 0), ("50%", "50", 0),
    ("0.5", "50%", 0), ("1e3", "1000", 1), ("1.01", "1", 0)])
def test_exact_match(answer, gold, score):
    assert exact_match(answer, gold) == score


@pytest.mark.parametrize("answer,gold,score", [
    ("red blue", "blue green", 0.5), ("a red red blue", "red blue", 0.8),
    ("", "x", 0), ("the", "", 1), ("1.00001", "1", 1),
    ("-1", "1", 0), ("1.0", "10", 0), ("50%", "50", 0)])
def test_token_f1(answer, gold, score):
    assert token_f1(answer, gold) == pytest.approx(score)


def test_numeric_tolerance_and_normalization():
    assert numeric_match(".0000001", "0")
    assert numeric_match("12.50001%", "12.5%")
    assert not numeric_match("twelve", "12")
    assert normalize_answer("The CAT, an animal. [doc:c2]") == "cat animal"


def test_recall_top5_and_duplicate_hits():
    assert recall_at_k(["a", "a", "b", "x", "y", "c"], ["a", "b", "c", "c"]) == 2 / 3
    assert recall_at_k([], ["a"]) == 0
    assert recall_at_k(["a"], []) is None


def test_abstention_f1_accuracy_and_no_positives():
    scores = abstention_scores([True, True, False, False], [True, False, True, False])
    assert scores == {"abstention_f1": 0.5, "abstention_accuracy": 0.5}
    assert abstention_scores([False], [False]) == {"abstention_f1": 0, "abstention_accuracy": 1}
    assert abstention_scores([], [])["abstention_accuracy"] is None


def test_latency_percentiles_interpolate():
    assert percentile([4, 1, 3, 2], 50) == 2.5
    assert percentile([4, 1, 3, 2], 95) == pytest.approx(3.85)
    assert percentile([2], 95) == 2
    assert percentile([], 50) is None


def test_summary_max_gold_and_metric_denominators():
    questions = [EvalQuestion(qid=str(i), dataset="scholar_bench", split="dev",
        question="?", gold_answers=["alternative", "red blue"],
        gold_chunk_ids=["c1", "c2"], gold_doc_ids=["p1"], is_unanswerable=i == 2)
        for i in range(3)]
    predictions = [
        EvalPrediction(qid="0", baseline="b1", answer="Red blue [doc:c1]",
            retrieved_chunk_ids=["c1"], retrieved_doc_ids=["p1"], latency_ms=1000,
            prompt_tokens=10, completion_tokens=2, cost_rmb=0.1),
        EvalPrediction(qid="1", baseline="b2", answer="no", latency_ms=2000,
            prompt_tokens=20, completion_tokens=4, cost_rmb=0.2,
            metadata={"sql_exec_ok": True, "sql_first_pass_ok": False}),
        EvalPrediction(qid="2", baseline="b1", answer="UNANSWERABLE", latency_ms=3000,
            prompt_tokens=30, completion_tokens=6)]
    questions[2].metadata["retrieval_eligible"] = False
    summary = summarize(questions, predictions)
    assert summary["exact_match"] == summary["token_f1"] == 2 / 3
    assert summary["recall_at_5"] == 0.5 and summary["doc_recall_at_5"] == 1
    assert summary["retrieval_chunk_n"] == summary["sql_n"] == 1
    assert summary["sql_exec_success_rate"] == 1 and summary["sql_first_pass_success_rate"] == 0
    assert summary["abstention_f1"] == summary["abstention_accuracy"] == 1
    assert summary["latency_p50_s"] == 2 and summary["latency_p95_s"] == pytest.approx(2.9)
    assert summary["avg_prompt_tokens"] == 20 and summary["avg_completion_tokens"] == 4
    assert summary["total_cost_rmb"] == pytest.approx(0.3)
    assert "| 完全匹配率（EM） |" in markdown_summary(summary)
    empty = summarize([], [])
    assert empty["exact_match"] is None and empty["total_cost_rmb"] == 0
    assert "N/A" in markdown_summary(empty)


def test_sql_heal_counts_are_weighted_by_errors_and_tool_steps_include_all_questions():
    """三次错误只有两次修复，不能用两个题内比例的均值代替总事件比例。"""
    questions = [EvalQuestion(qid=str(i), dataset="scholar_bench", split="dev",
                             question="?", gold_answers=["ok"]) for i in range(3)]
    predictions = [EvalPrediction(qid=str(i), answer="ok", baseline="b4", metadata=metadata)
                   for i, metadata in enumerate([
                       {"sql_error_count": 2, "sql_self_heal_count": 1, "tool_steps": 6},
                       {"sql_error_count": 1, "sql_self_heal_count": 1, "tool_steps": 4},
                       {"tool_steps": 2}])]
    summary = summarize(questions, predictions)
    assert summary["sql_error_count"] == 3 and summary["sql_self_heal_count"] == 2
    assert summary["sql_self_heal_rate"] == pytest.approx(2 / 3)
    assert summary["avg_tool_steps"] == 4
    assert summarize([questions[2]], [predictions[2]])["sql_self_heal_rate"] is None
    assert summarize([], [])["avg_tool_steps"] is None


def test_m3_verifier_and_conflict_metrics_have_independent_denominators():
    """未启用核验与没有冲突标签的题都不应被当作负例加入检测分母。"""
    qs = [EvalQuestion(qid=str(i), dataset="scholar_bench_conflict", split="test",
        question="?", gold_answers=["ok"], metadata={"has_conflict": flag})
        for i, flag in enumerate([True, True, False, False])]
    ps = [EvalPrediction(qid=str(i), metadata={"conflict_detected": flag,
        "citation_precision": 0.5 if i == 0 else None, "sentence_faithfulness": 0.75 if i == 0 else None})
        for i, flag in enumerate([True, False, True, None])]
    assert citation_precision(ps) == 0.5 and sentence_faithfulness(ps) == 0.75
    score = conflict_detection_f1(qs, ps)
    assert score["conflict_n"] == 3 and score["conflict_detection_precision"] == 0.5
    assert score["conflict_detection_recall"] == score["conflict_detection_f1"] == 0.5
    assert conflict_detection_f1([], ps)["conflict_detection_f1"] is None


@pytest.mark.parametrize("answer,expected", [
    ("UNANSWERABLE", True), ("  unanswerable\n\n原因说明：缺少证据。", True),
    ("[doc:p#c] \nUnanswerable: insufficient evidence [sql:q1]", True),
    ("[controlled:c1] UNANSWERABLE。", True), ("UNANSWERABLEish", False),
    ("UNANSWERABLE_extra", False), ("The answer is UNANSWERABLE", False), ("", False),
])
def test_unanswerable_prefix_has_word_boundary(answer, expected):
    """真实模型的拒答说明可评分，但普通答案提及拒答词不能误判。"""
    assert is_unanswerable_text(answer) is expected


def test_summary_scores_explained_abstentions_only_for_unanswerable_gold():
    questions = [EvalQuestion(qid=str(i), dataset="scholar_bench", split="dev",
        question="?", gold_answers=["42"], is_unanswerable=i == 0) for i in range(3)]
    predictions = [EvalPrediction(qid=str(i), answer=answer) for i, answer in enumerate([
        " [doc:p#c] unanswerable\n\n原因说明：缺少实验条件。", "UNANSWERABLE: missing evidence", "42 [sql:q1]"])]
    summary = summarize(questions, predictions)
    assert summary["exact_match"] == summary["token_f1"] == pytest.approx(2 / 3)
    assert summary["abstention_f1"] == summary["abstention_accuracy"] == pytest.approx(2 / 3)
    single = summarize(questions[:1], predictions[:1])
    assert single["exact_match"] == single["token_f1"] == single["abstention_f1"] == 1.0
