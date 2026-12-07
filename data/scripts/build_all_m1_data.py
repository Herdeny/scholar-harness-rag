"""Materialize and verify all three Milestone 1 datasets without model APIs.

Example::

    python -m data.scripts.build_all_m1_data --raw-dir data/raw --output-dir data/processed --seed 42

Dependencies: requests, beautifulsoup4, lxml, PyYAML (pytest for tests).
Downloads are cached; rerunning rebuilds deterministic splits and SQLite files.
"""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3

from data.scripts import build_hybridqa, build_qasper, build_scholar_bench
from data.scripts.common import parser, read_jsonl, validate_record, write_json


def verify_dataset(out: Path, split_files: list[str]) -> dict:
    chunks = read_jsonl(out / "chunks.jsonl")
    flat = read_jsonl(out / "flattened_chunks.jsonl")
    chunk_ids = {c["chunk_id"] for c in chunks}
    flat_ids = {c["chunk_id"] for c in flat}
    assert len(chunk_ids) == len(chunks), f"Duplicate chunk IDs: {out}"
    assert len(flat_ids) == len(flat), f"Duplicate flattened chunk IDs: {out}"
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
                assert build_scholar_bench.sql_answers(db, q["gold_sql"]) == expected, q["qid"]
    stats["acceptance_passed"] = True
    write_json(output_dir / "manifest_stats.json", stats)
    return stats


def main():
    args = parser(__doc__).parse_args()
    stats = build(args.raw_dir, args.output_dir, args.seed)
    print(json.dumps({name: {k: v for k, v in value.items() if k != "sqlite_rows"}
                      if isinstance(value, dict) else value for name, value in stats.items()}, indent=2))


if __name__ == "__main__":
    main()
