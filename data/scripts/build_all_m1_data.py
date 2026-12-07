"""统一构建并验收 M1 的三套数据，不调用模型 API。

入口：python -m data.scripts.build_all_m1_data --raw-dir data/raw --output-dir data/processed --seed 42
下载会复用缓存；重复运行重建固定种子切分与 SQLite 数据库。"""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3

from data.scripts import build_hybridqa, build_qasper, build_scholar_bench
from data.scripts.common import parser, read_jsonl, validate_record, write_json


def verify_dataset(out: Path, split_files: list[str]) -> dict:
    """检查文档块与问题契约、ID 唯一性，以及所有金标准引用确实指向已输出语料。"""
    chunks = read_jsonl(out / "chunks.jsonl")
    flat = read_jsonl(out / "flattened_chunks.jsonl")
    chunk_ids = {c["chunk_id"] for c in chunks}
    flat_ids = {c["chunk_id"] for c in flat}
    assert len(chunk_ids) == len(chunks), f"Duplicate chunk IDs: {out}"
    assert len(flat_ids) == len(flat), f"Duplicate flattened chunk IDs: {out}"
    # 拍平语料必须包含全部原文块；新增表格行可额外存在，但不能丢原文。
    assert chunk_ids <= flat_ids
    docs = {c["paper_id"] for c in chunks}
    tables = {c["table_id"] for c in flat if c["table_id"]}
    for c in chunks + flat:
        validate_record(c)
    questions = []
    for filename in split_files:
        questions.extend(read_jsonl(out / filename))
    assert len({q["qid"] for q in questions}) == len(questions)
    for q in questions:
        validate_record(q)
        assert set(q["gold_chunk_ids"]) <= chunk_ids, q["qid"]
        assert set(q["gold_doc_ids"]) <= docs, q["qid"]
        assert set(q["gold_table_ids"]) <= tables, q["qid"]
    return {"contract_records_checked": len(chunks) + len(flat) + len(questions),
            "gold_references_valid": True, "unique_chunk_ids": True}


def build(raw_dir: Path, output_dir: Path, seed=42) -> dict:
    """依次构建三套数据，校验数量、引用和 Scholar-Bench 金标准 SQL，再输出总清单。"""
    stats = {"seed": seed, "api_spend_rmb": 0.0, "schema_version": 1}
    for name, builder, splits in [
        ("hybridqa", build_hybridqa, ["eval_300.jsonl", "dev_tune.jsonl"]),
        ("qasper", build_qasper, ["eval_180.jsonl", "dev_30.jsonl"]),
        ("scholar_bench", build_scholar_bench, ["dev_smoke_20.jsonl"]),
    ]:
        stats[name] = builder.build(raw_dir, output_dir, seed)
        stats[name].update(verify_dataset(output_dir / name, splits))
    scholar = stats["scholar_bench"]["sqlite_rows"]
    assert stats["hybridqa"]["eval_questions"] == 300 and stats["hybridqa"]["dev_questions"] == 50
    assert stats["qasper"]["eval_questions"] == 180 and stats["qasper"]["dev_questions"] == 30
    assert scholar["papers"] >= 30 and scholar["metrics_results"] >= 150 and scholar["citations"] >= 100
    with sqlite3.connect(output_dir / "scholar_bench" / "scholar_bench.sqlite") as db:
        for q in read_jsonl(output_dir / "scholar_bench" / "dev_smoke_20.jsonl"):
            if q["gold_sql"]:
                expected = q["metadata"].get("sql_answers", q["gold_answers"])
                # 重放金标准 SQL，确认导出的答案与当前数据库一致。
                assert build_scholar_bench.sql_answers(db, q["gold_sql"]) == expected, q["qid"]
    stats["acceptance_passed"] = True
    write_json(output_dir / "manifest_stats.json", stats)
    return stats


def main():
    """解析通用参数，打印去除逐表行数明细的构建摘要。"""
    args = parser(__doc__).parse_args()
    stats = build(args.raw_dir, args.output_dir, args.seed)
    print(json.dumps({name: {k: v for k, v in value.items() if k != "sqlite_rows"}
                      if isinstance(value, dict) else value for name, value in stats.items()}, indent=2))


if __name__ == "__main__":
    main()
