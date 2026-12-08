"""M3 边界集的零 API 离线测试：小库复现、逐题真值和本机物化验收。

夹具故意包含真实跨论文异分、同分、重复实验口径以及带单引号的实体，
避免测试只复述生成器的计数。真实语料不存在时仅跳过共享目录验收。
"""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3

import pytest

from data.scripts import build_m3_boundary_sets as boundary
from scholar_harness.contracts import EvalQuestion


def read_jsonl(path):
    """直接读取产物，以输出文件为测试对象，而非仅检查内存返回值。"""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def file_hash(path):
    """用于确认构建过程没有改动 SQLite 和原始块。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def corpus(tmp_path):
    """三篇论文共享模型和数据集；共 36 条实验，其中跨论文既有同分也有异分。"""
    data = tmp_path / "corpus"
    data.mkdir()
    chunks = []
    with sqlite3.connect(data / "scholar_bench.sqlite") as db:
        db.executescript("""
            CREATE TABLE papers(paper_id TEXT PRIMARY KEY, arxiv_id TEXT, title TEXT,
                authors_json TEXT, year INTEGER, venue TEXT, primary_category TEXT, abstract TEXT, md_path TEXT);
            CREATE TABLE models(model_id TEXT PRIMARY KEY, model_name TEXT, family TEXT,
                param_size_b REAL, open_weights INTEGER, org TEXT, release_year INTEGER);
            CREATE TABLE datasets(dataset_id TEXT PRIMARY KEY, dataset_name TEXT, task_type TEXT,
                domain TEXT, metric_primary TEXT, num_examples INTEGER);
            CREATE TABLE metrics_results(result_id TEXT PRIMARY KEY, paper_id TEXT, model_id TEXT,
                dataset_id TEXT, metric_name TEXT, metric_value REAL, metric_unit TEXT, split TEXT,
                setting_notes TEXT, source_table_ref TEXT, is_reported_baseline INTEGER);
            CREATE TABLE citations(citation_id TEXT PRIMARY KEY, citing_paper_id TEXT,
                cited_arxiv_id TEXT, cited_title TEXT, section_type TEXT, context_snippet TEXT);
        """)
        for model in range(3):
            db.execute("INSERT INTO models VALUES (?,?,?,?,?,?,?)",
                       (f"m{model}", f"Model '{model}'", "fixture", 7.0, model % 2, "local", 2024))
        for dataset in range(2):
            db.execute("INSERT INTO datasets VALUES (?,?,?,?,?,?)",
                       (f"d{dataset}", f"Bench '{dataset}'", "QA", "AI", "EM", 100))
        for paper in range(3):
            pid, title = f"p{paper}", f"Study '{paper}'"
            db.execute("INSERT INTO papers VALUES (?,?,?,?,?,?,?,?,?)",
                       (pid, pid, title, "[]", 2024, "arXiv", "cs.AI", "Retrieval study", ""))
            db.execute("INSERT INTO citations VALUES (?,?,?,?,?,?)",
                       (f"cite{paper}", pid, "external", "Prior fixture study", "method", "A baseline"))
            method = f"Method {paper} combines sparse and dense retrieval with strategy {paper}."
            chunks.append(dict(chunk_id=f"{pid}#method", paper_id=pid, title=title,
                section_path="2 Method", section_type="method", chunk_index=0,
                text=method, table_id=None, metadata={}))
            table_text = "| Model | Dataset | Metric | Split | Value |\n| --- | --- | --- | --- | --- |\n"
            table_id = f"{pid}#table1"
            for model in range(3):
                for dataset in range(2):
                    for split in range(2):
                        # p0 与 p1 的模型 0 同分，其余模型异分；同一键还保留两种 split。
                        value = float(50 + model * 4 + dataset + (paper if model else 0) + split)
                        rid = f"r{paper}{model}{dataset}{split}"
                        db.execute("INSERT INTO metrics_results VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                            (rid, pid, f"m{model}", f"d{dataset}", "EM", value, "percent_points",
                             ["test", "dev"][split], "retrieval_top_k=5", table_id, 1))
                        table_text += f"| Model '{model}' | Bench '{dataset}' | EM | {split} | {value} |\n"
            chunks.append(dict(chunk_id=f"{pid}#table", paper_id=pid, title=title,
                section_path="3 Results", section_type="table", chunk_index=1,
                text=table_text, table_id=table_id, metadata={}))
    (data / "chunks.jsonl").write_text("".join(json.dumps(c) + "\n" for c in chunks), encoding="utf-8")
    return data


@pytest.fixture
def built(corpus, tmp_path):
    """每项测试在独立输出目录构造，不向仓库或共享底库写入夹具。"""
    root = tmp_path / "output"
    manifest = boundary.build(corpus, root, seed=42)
    return root / "boundary", manifest


def question_files(directory):
    """三个问题文件都必须能直接被 eval runner 的 EvalQuestion 加载逻辑消费。"""
    return {name: read_jsonl(directory / name) for name in
            ("multi_turn_32.jsonl", "conflict_30.jsonl", "unanswerable_40.jsonl")}


def test_deterministic_output_and_immutable_corpus(corpus, tmp_path):
    """同种子逐字节复现；换种子改变实体抽样；底库与原块哈希保持不变。"""
    hashes = {p.name: file_hash(p) for p in corpus.iterdir()}
    for name, seed in (("first", 42), ("second", 42), ("different", 7)):
        boundary.build(corpus, tmp_path / name, seed)
    first = tmp_path / "first" / "boundary"
    second = tmp_path / "second" / "boundary"
    assert len(list(first.iterdir())) == 5
    for path in first.iterdir():
        assert path.read_bytes() == (second / path.name).read_bytes()
    assert (first / "multi_turn_32.jsonl").read_bytes() != (
        tmp_path / "different" / "boundary" / "multi_turn_32.jsonl").read_bytes()
    assert {p.name: file_hash(p) for p in corpus.iterdir()} == hashes


def test_contract_sql_truth_and_references(corpus, built):
    """独立执行每个 SQL 并核对金标准，额外检查文档/块/表的真实归属。"""
    directory, manifest = built
    chunks = {c["chunk_id"]: c for c in read_jsonl(corpus / "chunks.jsonl")}
    table_ids = {c["table_id"] for c in chunks.values() if c["table_id"]}
    checked = 0
    with sqlite3.connect(corpus / "scholar_bench.sqlite") as db:
        for records in question_files(directory).values():
            for record in records:
                q = EvalQuestion.model_validate(record)
                assert q.model_dump() == record
                assert set(q.gold_table_ids) <= table_ids
                for cid in q.gold_chunk_ids:
                    assert chunks[cid]["paper_id"] in q.gold_doc_ids
                if q.gold_sql:
                    expected = [" | ".join("NULL" if v is None else str(v) for v in row)
                                for row in db.execute(q.gold_sql)]
                    assert expected and expected == q.gold_answers
                    checked += 1
                if "verification_sql" in q.metadata:
                    expected = [" | ".join(str(v) for v in row)
                                for row in db.execute(q.metadata["verification_sql"])]
                    assert expected == q.metadata["verified_sql_answers"]
                    checked += 1
    assert manifest["verification"]["sql_pass_count"] == checked == 104
    assert manifest["source_sha256"] == {p.name: file_hash(p) for p in corpus.iterdir()}
    assert manifest["verification"]["all_refs_valid"] is True
    assert manifest["api_spend_rmb"] == 0.0


def test_multi_turn_history_and_doc_truth(corpus, built):
    """后续问题有省略指代，而 resolved_question 与金标准仍绑定首轮实体。"""
    directory, manifest = built
    groups = defaultdict(list)
    chunks = {c["chunk_id"]: c for c in read_jsonl(corpus / "chunks.jsonl")}
    for q in read_jsonl(directory / "multi_turn_32.jsonl"):
        groups[q["metadata"]["session_id"]].append(q)
    assert len(groups) == manifest["multi_turn"]["sessions"] == 32
    assert sum(map(len, groups.values())) == manifest["multi_turn"]["turns"] == 128
    for session_id, turns in groups.items():
        assert [q["metadata"]["turn_index"] for q in turns] == [0, 1, 2, 3]
        assert [q["metadata"]["requires_history"] for q in turns] == [False, True, True, True]
        assert [q["metadata"]["turn_kind"] for q in turns] == [
            "sql_initial", "coref_doc", "progressive_sql", "cross_paper_compare"]
        assert len({q["metadata"]["paper_id"] for q in turns}) == 1
        assert all(q["qid"].startswith(session_id) for q in turns)
        pid = turns[0]["metadata"]["paper_id"]
        assert all(f"Study '{pid[-1]}'" in q["metadata"]["resolved_question"] for q in turns)
        assert turns[1]["gold_answers"] == [chunks[turns[1]["gold_chunk_ids"][0]]["text"]]
        assert turns[3]["metadata"]["comparison_paper_id"] != pid
        assert turns[3]["metadata"]["compression_probe"] is True
        for cid in turns[3]["gold_chunk_ids"]:
            assert chunks[cid]["text"] in turns[3]["gold_answers"][0]


def test_conflict_balance_mining_and_evidence(corpus, built):
    """对照确有同分原表；受控样本有真实锚点；真实异分逐条回查模型、数据集、指标。"""
    directory, manifest = built
    records = read_jsonl(directory / "conflict_30.jsonl")
    packs = {p["qid"]: p for p in read_jsonl(directory / "conflict_evidence_packs.jsonl")}
    chunks = {c["chunk_id"]: c for c in read_jsonl(corpus / "chunks.jsonl")}
    assert len(records) == len(packs) == 30
    assert Counter(q["metadata"]["has_conflict"] for q in records) == {True: 20, False: 10}
    assert manifest["conflict"]["real_positive"] == 10
    types = Counter(q["metadata"]["conflict_type"] for q in records)
    assert types["controlled_prose_vs_table"] == types["controlled_inter_paper_baseline"] == 5
    for q in records:
        meta, pack = q["metadata"], packs[q["qid"]]
        assert q["dataset"] == "scholar_bench_conflict" and q["answer_type"] == "conflict"
        assert q["is_unanswerable"] is False
        for key in ("source_a", "text_a", "value_a", "source_b", "text_b", "value_b", "conflict_type"):
            assert meta[key] == pack[key]
        assert (meta["value_a"] != meta["value_b"]) == meta["has_conflict"]
        assert meta["text_a"] in q["question"] and meta["text_b"] in q["question"]
        for key in ("original_chunk_a", "original_chunk_b"):
            assert meta[key]["text"] == chunks[meta[key]["chunk_id"]]["text"]
            assert meta[key]["chunk_id"] in q["gold_chunk_ids"]
        if meta["synthetic"]:
            assert meta["source_b"].startswith("controlled:")
            assert meta["transformation"]["original_value"] == meta["source_a_row"]["metric_value"]
            assert meta["transformation"]["replacement_value"] == meta["value_b"]
        elif meta["has_conflict"]:
            a, b = meta["source_a_row"], meta["source_b_anchor_row"]
            assert a["paper_id"] != b["paper_id"]
            assert all(a[key] == b[key] for key in ("model_id", "dataset_id", "metric_name"))
            assert a["metric_value"] != b["metric_value"]
        else:
            assert not meta["synthetic"] and meta["transformation"] is None
            assert str(meta["value_b"]) in meta["original_chunk_b"]["text"]


def test_no_natural_conflicts_uses_only_grounded_controls(corpus, tmp_path):
    """真实异分不足十个时全部保留；完全没有时不虚报挖掘数量。"""
    with sqlite3.connect(corpus / "scholar_bench.sqlite") as db:
        db.execute("UPDATE metrics_results SET model_id=paper_id || model_id")
        # 保留模型外键对应关系，确保不是因 JOIN 漏行而消失。
        models = db.execute("SELECT * FROM models").fetchall()
        db.execute("DELETE FROM models")
        for paper in range(3):
            db.executemany("INSERT INTO models VALUES (?,?,?,?,?,?,?)",
                           [(f"p{paper}" + row[0], *row[1:]) for row in models])
    manifest = boundary.build(corpus, tmp_path / "none")
    assert manifest["conflict"]["natural_candidates"] == manifest["conflict"]["real_positive"] == 0
    assert manifest["conflict"]["controlled_positive"] == 20
    # 再让恰好两条同键跨论文记录共享模型，其他键仍不匹配。
    with sqlite3.connect(corpus / "scholar_bench.sqlite") as db:
        db.execute("UPDATE metrics_results SET model_id='p0m1' WHERE result_id='r1100'")
    manifest = boundary.build(corpus, tmp_path / "few")
    assert 0 < manifest["conflict"]["natural_candidates"] < 10
    assert manifest["conflict"]["real_positive"] == manifest["conflict"]["natural_candidates"]


def test_abstention_balance_and_absence(corpus, built):
    """独立查询全部拒答目标，确认不是仅靠标记凑足数量，且可答对照确有数据。"""
    directory, manifest = built
    records = read_jsonl(directory / "unanswerable_40.jsonl")
    assert len(records) == 40
    assert Counter(q["is_unanswerable"] for q in records) == {True: 30, False: 10}
    assert Counter(q["metadata"]["abstention_category"] for q in records) == {
        "missing_experiment_condition": 8, "untested_metric": 8,
        "out_of_corpus_paper": 7, "out_of_domain": 7, "answerable_control": 10}
    all_text = (corpus / "chunks.jsonl").read_text().casefold()
    with sqlite3.connect(corpus / "scholar_bench.sqlite") as db:
        for q in records:
            if not q["is_unanswerable"]:
                assert db.execute(q["gold_sql"]).fetchall()
                assert q["gold_answers"] != ["UNANSWERABLE"]
                continue
            meta, target = q["metadata"], q["metadata"]["target"]
            assert q["gold_answers"] == ["UNANSWERABLE"]
            assert db.execute(meta["absence_sql"]).fetchall() == []
            assert meta["absence_verified"] is True and meta["absence_row_count"] == 0
            if meta["abstention_category"] == "missing_experiment_condition":
                assert target["condition_marker"] not in all_text
                assert not db.execute("SELECT 1 FROM metrics_results WHERE setting_notes LIKE ?",
                                      ("%" + target["condition_marker"] + "%",)).fetchall()
            elif meta["abstention_category"] == "untested_metric":
                paper_text = " ".join(c["text"] for c in read_jsonl(corpus / "chunks.jsonl")
                                      if c["paper_id"] == target["paper_id"]).casefold()
                assert target["metric_name"].casefold() not in paper_text
            elif meta["abstention_category"] == "out_of_corpus_paper":
                assert target["paper_title"].casefold() not in all_text
                assert not db.execute("SELECT 1 FROM papers WHERE lower(title)=lower(?)",
                                      (target["paper_title"],)).fetchall()
    assert manifest["verification"]["absence_pass_count"] == 30


@pytest.mark.parametrize("corruption", ["sql", "chunk", "absence"])
def test_verifier_rejects_corrupted_truth(corpus, built, corruption):
    """负向测试：篡改答案、造假引用或把缺失查询改成有记录，都必须拒绝通过。"""
    directory, _ = built
    chunks = read_jsonl(corpus / "chunks.jsonl")
    q = read_jsonl(directory / ("unanswerable_40.jsonl" if corruption == "absence" else "multi_turn_32.jsonl"))[0]
    if corruption == "sql":
        q["gold_answers"] = ["错误答案"]
    elif corruption == "chunk":
        q["gold_chunk_ids"] = ["nonexistent#chunk"]
    else:
        q["metadata"]["absence_sql"] = "SELECT result_id FROM metrics_results LIMIT 1"
    with sqlite3.connect(corpus / "scholar_bench.sqlite") as db, pytest.raises(ValueError):
        boundary.verify_records(db, [q], chunks)


def test_materialized_corpus_boundary_manifest():
    """本机真实语料验收：同时核对清单与实际文件，避免接受过期或虚报的计数。"""
    directory = boundary.SHARED_DATA / "boundary"
    if not (boundary.SHARED_DATA / "scholar_bench.sqlite").exists():
        pytest.skip("本机未提供共享 Scholar-Bench 语料")
    manifest = json.loads((directory / "boundary_manifest.json").read_text(encoding="utf-8"))
    assert manifest["all_refs_valid"] is True
    assert manifest["api_spend_rmb"] == 0.0
    assert manifest["multi_turn"]["sessions"] >= 30
    assert manifest["conflict"]["total"] == 30
    assert manifest["conflict"]["positive"] == 20 and manifest["conflict"]["negative"] == 10
    assert manifest["abstention"]["total"] == 40
    assert manifest["abstention"]["unanswerable"] == 30 and manifest["abstention"]["answerable"] == 10
    files = question_files(directory)
    assert len(files["multi_turn_32.jsonl"]) == manifest["multi_turn"]["turns"]
    assert sum(q["metadata"]["has_conflict"] for q in files["conflict_30.jsonl"]) == 20
    assert len(files["conflict_30.jsonl"]) == 30
    assert sum(q["is_unanswerable"] for q in files["unanswerable_40.jsonl"]) == 30
    assert len(files["unanswerable_40.jsonl"]) == 40
    records = [q for group in files.values() for q in group]
    for q in records:
        EvalQuestion.model_validate(q)
    with sqlite3.connect(boundary.SHARED_DATA / "scholar_bench.sqlite") as db:
        sql_count, absence_count = boundary.verify_records(db, records,
            read_jsonl(boundary.SHARED_DATA / "chunks.jsonl"))
    assert sql_count == manifest["verification"]["sql_pass_count"]
    assert absence_count == manifest["verification"]["absence_pass_count"] == 30
