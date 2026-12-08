"""离线验证句界、伪引用、数值支持、一次补查、冲突呈报与校准拒答（0 RMB）。"""

import json

import pytest

from scholar_harness.harness.state import VerifiedFact
from scholar_harness.llm.cache import LLMDiskCache
from scholar_harness.llm.client import UnifiedLLMClient
from scholar_harness.verifier import (
    SelfRAGVerifier,
    VerificationReport,
    build_observed_evidence,
    extract_citations,
    split_sentences,
)

DOC = "doc:2310.11511#c0003"
SQL = "sql:q1"
FACT = "Atlas achieves 78.5% accuracy on MMLU."


@pytest.mark.parametrize("text, expected", [
    (f"Atlas has 81.4% accuracy [{DOC}]. Next result [sql:q1].",
     [f"Atlas has 81.4% accuracy [{DOC}].", "Next result [sql:q1]."]),
    (f"论文 2310.11511 准确率为81.4%[{DOC}]。后续结果[sql:q1]！",
     [f"论文 2310.11511 准确率为81.4%[{DOC}]。", "后续结果[sql:q1]！"]),
    (f"Atlas reaches 81.4%. [{DOC}] [sql:q1] Another sentence!",
     [f"Atlas reaches 81.4%. [{DOC}] [sql:q1]", "Another sentence!"]),
    ("第一句。\n\n第二句？第三句", ["第一句。", "第二句？", "第三句"]),
    ("[doc:2310.11511#c0003]", [f"[{DOC}]"]),
    ("", []),
])
def test_sentence_boundaries_keep_decimals_ids_and_tags(text, expected):
    """中英文句界不能切断数字或把句尾引用留给下一句。"""
    assert split_sentences(text) == expected


def test_extract_citations_preserves_normalized_order_and_occurrences():
    assert extract_citations(f"[{DOC}] [sql:q1] [{DOC}] [other:x]") == [DOC, SQL, DOC]


def test_build_observed_evidence_merges_facts_and_real_sql_rows():
    facts = [VerifiedFact(source_id=DOC, claim="Atlas", snippet="accuracy 78.5%"),
             VerifiedFact(source_id=DOC, claim="MMLU")]
    evidence = build_observed_evidence(facts, {SQL: {"ok": True, "rows": [{"accuracy": 78.5}], "sql": "SELECT 99"}})
    assert all(part in evidence[DOC] for part in ["Atlas", "MMLU", "78.5%"])
    assert json.loads(evidence[SQL]) == [{"accuracy": 78.5}]
    assert "99" not in evidence[SQL]
    assert build_observed_evidence([], {"[sql:q2]": "serialized rows"}) == {"sql:q2": "serialized rows"}


def test_sql_ledger_without_raw_tool_rows_handles_duplicate_or_truncated_json():
    """真实账本会截断长 SQL 行；核验器仍须可处理，不能因 JSON 不完整崩溃。"""
    rows = '[{"model":"Atlas","dataset":"MMLU","accuracy":78.5}]'
    facts = [VerifiedFact(source_id=SQL, claim=rows, snippet=rows)]
    evidence = build_observed_evidence(facts)
    assert evidence[SQL] == rows
    assert not SelfRAGVerifier().verify(f"Atlas accuracy on MMLU is 78.5% [{SQL}].", evidence).abstained
    conflicts = SelfRAGVerifier().detect_conflicts({DOC: FACT, SQL: rows[:-2].replace("78.5", "81.4")})
    assert len(conflicts) == 1


def test_supported_answer_passes_and_report_roundtrips():
    answer = f"Atlas achieves 78.5% accuracy on MMLU [{DOC}]."
    report = SelfRAGVerifier().verify(answer, {DOC: FACT})
    assert report.verified_answer == answer
    assert report.citation_precision == report.sentence_faithfulness == 1.0
    assert not report.abstained
    assert report.sentence_checks[0].valid_citations == [DOC]
    assert report.sentence_checks[0].issue is None
    assert report.latency_ms > 0
    assert VerificationReport.model_validate_json(report.model_dump_json()) == report


def test_fabricated_citation_is_audited_and_removed_from_supported_sentence():
    report = SelfRAGVerifier().verify(f"Atlas achieves 78.5% accuracy on MMLU [{DOC}] [doc:fake#c99].", {DOC: FACT})
    check = report.sentence_checks[0]
    assert check.invalid_citations == ["doc:fake#c99"]
    assert check.issue == "fabricated_citation"
    assert check.supported
    assert report.citation_precision == 0.5
    assert "fake" not in report.verified_answer
    assert not report.abstained


def test_existing_but_irrelevant_citation_lowers_precision():
    report = SelfRAGVerifier().verify(f"Atlas accuracy on MMLU is 78.5% [{DOC}] [{SQL}].",
                                     {DOC: FACT, SQL: "Orion uses beam search."})
    assert report.citation_precision == 0.5
    assert report.sentence_faithfulness == 1


def test_fake_only_sentence_is_pruned_while_good_sentence_survives():
    report = SelfRAGVerifier().verify(
        f"Atlas achieves 78.5% accuracy on MMLU [{DOC}]. Unicorns reach 99% [doc:fake#c99].", {DOC: FACT})
    assert report.sentence_faithfulness == report.citation_precision == 0.5
    assert "Unicorns" not in report.verified_answer
    assert report.unsupported_claims == ["Unicorns reach 99% [doc:fake#c99]."]


@pytest.mark.parametrize("sentence", [
    "Atlas achieves 95.0% accuracy on MMLU.",
    "Atlas在MMLU上准确率为95.0%。",
    "Atlas achieves 78.5% accuracy and 95.0% recall on MMLU.",
])
def test_wrong_numeric_value_fails_despite_real_citation(sentence):
    verifier = SelfRAGVerifier()
    assert not verifier.check_sentence_support(sentence, [FACT])
    report = verifier.verify(f"{sentence} [{DOC}]", {DOC: FACT})
    assert report.sentence_checks[0].issue == "unsupported_claim"
    assert report.sentence_checks[0].valid_citations == [DOC]
    assert report.abstained and report.verified_answer == "UNANSWERABLE"
    assert report.citation_precision == report.sentence_faithfulness == 0


def test_numeric_rounding_and_identifiers_do_not_create_false_unsupported():
    verifier = SelfRAGVerifier()
    assert verifier.check_sentence_support(f"Paper 2310.11511 reports Atlas accuracy 78.50% [{DOC}].", [FACT])
    assert verifier.check_sentence_support("Atlas accuracy 78.5%.", ["Atlas accuracy 78.504%."])
    assert not verifier.check_sentence_support("Atlas accuracy 78.5%.", ["Atlas accuracy 78.52%."])
    assert verifier.check_sentence_support("GPT-4 has accuracy 78.5%.", ["GPT-4 accuracy 78.5%."])
    assert not verifier.check_sentence_support("Atlas accuracy is 95.0.", ["Atlas accuracy is 78.5."])
    assert verifier.check_sentence_support("论文2310.11511的Atlas准确率为78.5%。", ["Atlas准确率为78.5%。"])


def test_lexically_unrelated_evidence_does_not_support_sentence():
    assert not SelfRAGVerifier().check_sentence_support("Unicorns teleport across galaxies.", [FACT])


@pytest.mark.parametrize("suffix", ["", " [doc:fake#c99]", f" [{DOC}]"])
def test_one_shot_supplement_rescues_missing_or_unsupported_citation(suffix):
    calls = []
    evidence = {DOC: "Atlas achieves 70% accuracy on MMLU."}

    def supplement(claim):
        calls.append(claim)
        return {SQL: FACT}

    report = SelfRAGVerifier().verify(f"Atlas achieves 78.5% accuracy on MMLU{suffix}.", evidence,
                                     supplemental_search_fn=supplement)
    assert len(calls) == 1
    assert report.triggered_supplemental_check and not report.abstained
    assert f"[{SQL}]" in report.verified_answer
    assert "fake" not in report.verified_answer
    assert report.sentence_checks[0].supported
    assert evidence[SQL] == FACT


def test_supplement_batches_claims_and_never_retries_failed_lookup():
    calls = []

    def supplement(claim):
        calls.append(claim)
        return {}

    report = SelfRAGVerifier().verify("Unicorns fly at 99%. Dragons fly at 80%.", {DOC: FACT},
                                     supplemental_search_fn=supplement)
    assert len(calls) == 1 and "Unicorns" in calls[0] and "Dragons" in calls[0]
    assert report.triggered_supplemental_check and report.abstained
    assert len(report.unsupported_claims) == 2


def test_supported_draft_does_not_trigger_supplement():
    calls = []
    report = SelfRAGVerifier().verify(f"Atlas achieves 78.5% accuracy on MMLU [{DOC}].", {DOC: FACT},
                                     supplemental_search_fn=lambda claim: calls.append(claim))
    assert calls == [] and not report.triggered_supplemental_check


@pytest.mark.parametrize("source_b, evidence_b", [
    (SQL, '[{"model": "Atlas", "dataset": "MMLU", "accuracy": 81.4}]'),
    ("doc:paper-b#c1", "Atlas achieves 81.4% accuracy on MMLU."),
])
def test_cross_source_conflict_discloses_both_sources_and_values(source_b, evidence_b):
    report = SelfRAGVerifier().verify(f"Atlas achieves 78.5% accuracy on MMLU [{DOC}].",
                                     {DOC: FACT, source_b: evidence_b})
    assert report.conflict_detected and len(report.conflicts) == 1
    conflict = report.conflicts[0]
    assert (conflict.source_a, conflict.source_b) == (DOC, source_b)
    assert "冲突" in report.verified_answer
    assert all(part in report.verified_answer for part in [f"[{DOC}]", f"[{source_b}]", "78.5", "81.4"])


@pytest.mark.parametrize("source_b, evidence_b", [
    (SQL, '[{"model": "Atlas", "dataset": "MMLU", "accuracy": 78.5}]'),
    (SQL, "Atlas achieves 78.6% accuracy on MMLU."),
    (SQL, "Atlas achieves 0.785 accuracy on MMLU."),
    (SQL, "Atlas achieves 81.4% recall on MMLU."),
    (SQL, "Orion achieves 81.4% accuracy on MMLU."),
    (SQL, "Atlas achieves 81.4% accuracy on GSM8K."),
    (SQL, "Atlas was published on MMLU in 2024."),
    ("doc:2310.11511#c0004", "Atlas achieves 81.4% accuracy on MMLU."),
])
def test_consistent_or_incomparable_evidence_has_no_false_conflict(source_b, evidence_b):
    report = SelfRAGVerifier().verify(f"Atlas achieves 78.5% accuracy on MMLU [{DOC}].",
                                     {DOC: FACT, source_b: evidence_b})
    assert not report.conflict_detected
    assert report.conflicts == []


def test_multiple_metrics_in_json_do_not_cross_compare_accuracy_and_f1():
    evidence = {DOC: '[{"model":"Atlas","dataset":"MMLU","accuracy":78.5,"f1":90.0}]',
                SQL: '[{"model":"Atlas","dataset":"MMLU","accuracy":78.5,"f1":90.0}]'}
    assert SelfRAGVerifier().detect_conflicts(evidence) == []


def test_multiple_metrics_in_prose_do_not_cross_compare():
    evidence = {DOC: "Atlas MMLU accuracy 78.5%, F1 90.0%.", SQL: "Atlas MMLU accuracy 78.5%, F1 90.0%."}
    assert SelfRAGVerifier().detect_conflicts(evidence) == []


def test_plain_numeric_scale_conversion_and_sql_counts_are_not_conflicts():
    verifier = SelfRAGVerifier()
    assert verifier.detect_conflicts({DOC: "Atlas MMLU accuracy 0.785.", SQL: "Atlas MMLU accuracy 78.5."}) == []
    rows = '[{"model":"Atlas","dataset":"MMLU","metric":"accuracy","n_params":100,"score":78.5}]'
    assert verifier.detect_conflicts({DOC: FACT, SQL: rows}) == []


def test_existing_conflict_disclosure_is_not_duplicated():
    answer = f"存在数值冲突：Atlas MMLU accuracy 为78.5% [{DOC}]，另报81.4% [{SQL}]。"
    report = SelfRAGVerifier().verify(answer, {DOC: FACT, SQL: "Atlas MMLU accuracy 81.4%."})
    assert report.conflict_detected
    assert report.verified_answer.count("冲突") == 1


def test_explicit_conflict_note_overrides_small_difference_threshold():
    notes = [f"[{DOC}] 与 [{SQL}] 使用相同口径但数值冲突，请复核。"]
    conflicts = SelfRAGVerifier().detect_conflicts({DOC: FACT, SQL: "Atlas accuracy 78.6% on MMLU."}, notes)
    assert len(conflicts) == 1
    assert conflicts[0].description == notes[0]


@pytest.mark.parametrize("answer, evidence", [
    ("Some answer", {}),
    (" UNANSWERABLE: 缺少实验条件", {DOC: FACT}),
    (f"Atlas achieves 95% accuracy on MMLU [{DOC}].", {DOC: FACT}),
    ("Unicorns teleport across galaxies.", {DOC: FACT}),
    ("", {DOC: FACT}),
])
def test_empty_evidence_or_unsupported_draft_abstains(answer, evidence):
    report = SelfRAGVerifier().verify(answer, evidence)
    assert report.abstained and report.verified_answer == "UNANSWERABLE"
    assert report.abstention_reason and report.latency_ms >= 0


def test_zero_citation_metrics_distinguish_abstention_and_factual_draft():
    assert SelfRAGVerifier().verify("UNANSWERABLE", {}).citation_precision == 1
    assert SelfRAGVerifier().verify(FACT, {DOC: FACT}).citation_precision == 0


@pytest.mark.parametrize("decision, supported", [("SUPPORTED", True), ("UNSUPPORTED", False)])
def test_optional_mock_llm_entailment_is_offline(tmp_path, decision, supported):
    client = UnifiedLLMClient(provider="mock", cache=LLMDiskCache(tmp_path / "cache"), scripted_responses=[decision])
    verifier = SelfRAGVerifier(client, use_llm_entailment=True)
    assert verifier.check_sentence_support("Atlas achieves 78.5% accuracy on MMLU.", [FACT]) is supported
    # 数值硬约束在模型前执行；第二次错误数值检查不能消耗另一个脚本响应。
    assert not verifier.check_sentence_support("Atlas achieves 95% accuracy on MMLU.", [FACT])
    assert client.provider == "mock"


def test_numeric_sql_scalar_is_supported_without_entity_tokens():
    """标量统计答案没有英文实体词，但应通过真实 SQL 数字核对。"""
    report = SelfRAGVerifier().verify("78.5 [sql:q1]", {SQL: '[{"metric_value":78.5}]'})
    assert not report.abstained and report.citation_precision == 1
    assert SelfRAGVerifier().verify("99 [sql:q1]", {SQL: '[{"metric_value":78.5}]'}).abstained


def test_conflict_word_inside_source_id_is_not_disclosure():
    """受控来源 ID 带 conflict 字样，不代表草稿已经用自然语言披露冲突。"""
    controlled = "controlled:conflict_11:b"
    report = SelfRAGVerifier().verify(
        f"Atlas MMLU accuracy 78.5% [{DOC}]. Atlas MMLU accuracy 81.4% [{controlled}].",
        {DOC: FACT, controlled: "Atlas MMLU accuracy 81.4%."})
    assert report.conflict_detected and "冲突" in report.verified_answer
    assert controlled in report.verified_answer


def test_unlabelled_table_cells_are_not_cross_compared_as_same_metric():
    """同模型的多列分数没有指标名时，不能将所有数值笛卡尔积误报成冲突。"""
    assert SelfRAGVerifier().detect_conflicts({DOC: "| Atlas | 29.3 | 71.8 |", SQL: "| Atlas | 55.81 | 36.44 |"}) == []
