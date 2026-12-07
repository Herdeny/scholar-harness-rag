"""Offline fixtures plus acceptance checks for the materialized M1 corpus.

Run with PYTHONPATH=. .venv/bin/pytest -v tests/test_data_pipelines.py.
The optional real-data checks run whenever the shared manifest is present.
"""
from collections import Counter
import io
import json
from pathlib import Path
import sqlite3
import tarfile

import pytest
import requests
import yaml

from data.scripts import build_all_m1_data as all_data
from data.scripts import build_hybridqa as hybrid
from data.scripts import build_qasper as qasper
from data.scripts import build_scholar_bench as scholar
from data.scripts.common import (CHUNK_KEYS, QUESTION_KEYS, chunk, download, numeric_value,
                                 question, read_jsonl, split_disjoint, stable_id,
                                 validate_record, write_json, write_jsonl)


HTML = r"""<article>
<h1 class="ltx_title_document">Synthetic retrieval study</h1>
<span class="ltx_personname">A. Researcher</span>
<div class="ltx_abstract"><h6 class="ltx_title_abstract">Abstract</h6>
<p>A model with <math alttext="x_i^2"></math> retrieves evidence.</p></div>
<section><h2>1 Method</h2><p>Our approach combines sparse and dense retrieval.</p>
<section><h3>1.1 Training</h3><p>We optimize the objective.</p>
<div class="ltx_equation"><math display="block" alttext="L=\sum_i x_i^2"></math></div>
</section></section>
<section><h2>2 Experiments</h2>
<p>We compare a baseline <a href="#bib1">[1]</a>.</p>
<figure id="S2.T1"><figcaption>Table 1: Test accuracy (%) on Bench.</figcaption>
<table><thead><tr><th rowspan="2">Model</th><th colspan="2">Bench</th></tr>
<tr><th>Accuracy</th><th>F1</th></tr></thead><tbody>
<tr><td>Baseline</td><td>70.0</td><td>65.0</td></tr>
<tr><td>Ours</td><td>80.5</td><td>75.0</td></tr></tbody></table></figure>
<figure><figcaption>Figure 1: Retrieval architecture.</figcaption></figure>
<table><tr><td></td></tr></table>
</section>
<section class="ltx_bibliography"><h2>References</h2>
<ul><li class="ltx_bibitem" id="bib1"><span class="ltx_bib_title">Prior retrieval</span>
<a href="https://arxiv.org/abs/2005.11401v2">arXiv:2005.11401</a></li></ul></section>
</article>"""

LATEX = r"""\documentclass{article}
\title{Synthetic Study}\author{A. Researcher}
\begin{document}
\begin{abstract}A retrieval study with $x_i^2$.\end{abstract}
\section{Method}
Our approach retrieves evidence using $s(q,d)$.

\subsection{Training}
\begin{equation} L=\sum_i x_i^2 \end{equation}

\section{Experiments}
\begin{table}
\caption{Accuracy on Bench.}\label{tab:results}
\begin{tabular}{lr}
\toprule Model & Accuracy \\
\midrule Baseline & 70.0 \\
Ours & 80.5 \\
\bottomrule
\end{tabular}
\end{table}
\begin{thebibliography}{1}
\bibitem{rag} Prior retrieval. arXiv:2005.11401.
\end{thebibliography}
\end{document}
"""


@pytest.fixture
def wiki_table():
    return {"title": "Synthetic teams", "section_title": "Results", "intro": "Two teams.",
            "header": [["Team", []], ["Score", []], ["Score", []], ["1 rank", []]],
            "data": [[["Alpha", ["/wiki/Alpha"]], ["1,200", []], ["10.5%", []], ["1", []]],
                     [["Beta", ["/wiki/Beta"]], ["800", []], ["20.5%", []], ["2", []]]]}


def synthetic_qasper():
    """Eight papers, one question in each answer category per paper."""
    papers = {}
    for i in range(8):
        paragraph = f"Paper {i} combines sparse and dense retrieval for scientific questions."
        answers = [
            {"extractive_spans": ["sparse", "dense"]},
            {"free_form_answer": "It combines two retrievers."},
            {"yes_no": True},
            {"unanswerable": True},
        ]
        qas = []
        for j, fields in enumerate(answers):
            answer = {"unanswerable": False, "extractive_spans": [], "yes_no": None,
                      "free_form_answer": "", "evidence": [paragraph],
                      "highlighted_evidence": ["combines sparse and dense retrieval"]}
            answer.update(fields)
            qas.append({"question_id": f"{i}_{j}", "question": f"Question {i}.{j}?",
                        "answers": [{"answer": answer}]})
        papers[f"2001.{i:05d}"] = {
            "title": f"Paper {i}", "abstract": "Scientific retrieval.", "qas": qas,
            "full_text": [{"section_name": "Method", "paragraphs": [paragraph]},
                          {"section_name": "Method ::: Training", "paragraphs": ["We train the model."]}],
            "figures_and_tables": [{"file": "figure.png", "caption": "Figure 1: The architecture."}],
        }
    return papers


@pytest.mark.parametrize("text,expected", [
    ("1,200", 1200), ("−2.5%", -2.5), ("42 [1]", 42), ("17.0†", 17),
    ("12–14", None), ("3 ± 1", None), ("2023-01-01", None), ("N/A", None),
])
def test_numeric_values_preserve_ambiguity(text, expected):
    assert numeric_value(text) == expected


def test_hybrid_sql_numeric_aggregations_and_links(wiki_table):
    with sqlite3.connect(":memory:") as db:
        hybrid.create_schema(db)
        name = hybrid.insert_table(db, "teams", wiki_table)
        assert db.execute(f'SELECT MIN(score),MAX(score),AVG(score),COUNT(*) FROM "{name}"').fetchone() == (800, 1200, 1000.0, 2)
        assert db.execute(f'SELECT team FROM "{name}" ORDER BY score DESC').fetchall() == [("Alpha",), ("Beta",)]
        assert db.execute(f'SELECT score_raw,score_2 FROM "{name}" WHERE row_idx=0').fetchone() == ("1,200", 10.5)
        assert json.loads(db.execute("SELECT linked_doc_ids_json FROM table_cells WHERE col_name='team' AND row_idx=0").fetchone()[0]) == ["/wiki/Alpha"]
        types = {r[1]: r[2] for r in db.execute(f'PRAGMA table_info("{name}")')}
        assert types["score"] == "INTEGER" and types["score_2"] == "REAL"
        assert db.execute("SELECT row_count FROM tables_meta").fetchone()[0] == 2
        assert db.execute("SELECT COUNT(*) FROM table_cells").fetchone()[0] == 8
        assert db.execute("PRAGMA index_list(table_cells)").fetchall()
    assert len(set(hybrid.column_names([[h, []] for h in ["score_num", "score", "", "row_idx", "1 rank"]]))) == 5
    assert "| Alpha | 1,200 | 10.5% | 1 |" in hybrid.table_markdown(wiki_table)


def test_seeded_stratification_has_no_group_leakage():
    records = [{"qid": str(i), "group": str(i // 4), "category": str(i % 4)} for i in range(160)]
    args = (records, 40, 12, 42, lambda r: r["group"], lambda r: r["category"])
    evaluation, dev = split_disjoint(*args)
    assert (evaluation, dev) == split_disjoint(*args)
    assert not {r["qid"] for r in evaluation} & {r["qid"] for r in dev}
    assert not {r["group"] for r in evaluation} & {r["group"] for r in dev}
    assert Counter(r["category"] for r in dev) == {str(i): 3 for i in range(4)}
    assert {r["category"] for r in evaluation} == {str(i) for i in range(4)}
    other = split_disjoint(records, 40, 12, 43, lambda r: r["group"], lambda r: r["category"])
    assert (evaluation, dev) != other
    with pytest.raises(ValueError, match="Duplicate"):
        split_disjoint(records + records[:1], 40, 12, 42, lambda r: r["group"], lambda r: r["category"])


def test_html_hierarchy_math_tables_and_citation_context():
    paper = scholar.parse_html(HTML, "2401.00001")
    assert paper["title"] == "Synthetic retrieval study"
    assert paper["authors"] == ["A. Researcher"]
    assert "$x_i^2$" in paper["markdown"]
    assert r"$$L=\sum_i x_i^2$$" in paper["markdown"]
    assert "## 1 Method" in paper["markdown"] and "### 1.1 Training" in paper["markdown"]
    training = [c for c in paper["chunks"] if c["section_path"] == "1 Method > 1.1 Training"]
    assert training and all(c["section_type"] == "method" for c in training)
    assert len(paper["tables"]) == 1  # Empty layout table is omitted.
    table = paper["tables"][0]
    assert table["rows"][:2] == [["Model", "Bench", "Bench"], ["Model", "Accuracy", "F1"]]
    assert table["header_rows"] == 2 and table["ref"] == "S2.T1"
    assert "| Ours | 80.5 | 75.0 |" in paper["markdown"]
    assert any(c["section_type"] == "caption" and "architecture" in c["text"] for c in paper["chunks"])
    assert paper["citations"][0]["cited_arxiv_id"] == "2005.11401"
    assert paper["citations"][0]["section_type"] == "experiment"
    assert paper["citations"][0]["context_snippet"].startswith("We compare a baseline")
    for i, c in enumerate(paper["chunks"]):
        validate_record(c)
        assert c["chunk_id"] == f"2401.00001#c{i:04d}"


def test_latex_hierarchy_math_tables_and_bibliography():
    paper = scholar.parse_latex(LATEX, "2401.00001")
    assert paper["title"] == "Synthetic Study"
    assert "$x_i^2$" in paper["markdown"]
    assert r"$$ L=\sum_i x_i^2 $$" in paper["markdown"]
    assert "## Method" in paper["markdown"] and "### Training" in paper["markdown"]
    assert "| Model | Accuracy |\n| --- | --- |" in paper["markdown"]
    assert "| Ours | 80.5 |" in paper["markdown"]
    assert paper["tables"][0]["table_id"] == "2401.00001#tab:results"
    assert any(c["section_type"] == "caption" for c in paper["chunks"])
    assert any(c["section_path"] == "Method > Training" for c in paper["chunks"])
    assert paper["citations"][0]["cited_arxiv_id"] == "2005.11401"
    assert paper["abstract"] == "A retrieval study with $x_i^2$."


def test_latex_source_includes_without_extracting_paths(tmp_path):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for name, body in {"main.tex": r"\begin{document}\input{sections/method}\end{document}",
                           "sections/method.tex": r"\section{Method} Included prose.",
                           "refs.bbl": r"\bibitem{rag} arXiv:2005.11401",
                           "../../untrusted.txt": "not extracted"}.items():
            content = body.encode()
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    source = scholar.read_latex_source(stream.getvalue())
    assert "Included prose." in source and "2005.11401" in source
    assert not list(tmp_path.iterdir())
    assert scholar.read_latex_source(b"plain source") == "plain source"


def test_reviewed_metrics_schema_and_source_cell_provenance():
    paper = scholar.parse_html(HTML, "2401.00001")
    rules = {"S2.T1": {"header_rows": 2, "model_columns": [0],
                         "columns": [[1, "Bench", "accuracy", "Accuracy", "test"]]}}
    results = scholar.extract_metrics("2401.00001", paper["tables"], rules)
    assert [r["metric_value"] for r in results] == [70, 80.5]
    assert [r["is_reported_baseline"] for r in results] == [1, 0]
    notes = json.loads(results[1]["setting_notes"])
    assert notes["row_index"] == 3 and notes["column_index"] == 1
    assert notes["raw_value"] == "80.5" and "S2.T1" in notes["source_url"]
    with sqlite3.connect(":memory:") as db:
        scholar.create_schema(db)
        expected = {"papers", "models", "datasets", "metrics_results", "citations"}
        assert {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")} == expected
        db.execute("INSERT INTO papers(paper_id) VALUES ('2401.00001')")
        scholar.insert_metrics(db, results)
        joined = db.execute("SELECT m.model_name,d.dataset_name,r.metric_value FROM papers p JOIN metrics_results r USING(paper_id) JOIN models m USING(model_id) JOIN datasets d USING(dataset_id) ORDER BY r.metric_value").fetchall()
        assert joined == [("Baseline", "Bench", 70.0), ("Ours", "Bench", 80.5)]
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
    rules["S2.T1"]["columns"][0][3] = "Wrong dataset"
    with pytest.raises(ValueError, match="expected"):
        scholar.extract_metrics("2401.00001", paper["tables"], rules)
    with pytest.raises(ValueError, match="disappeared"):
        scholar.extract_metrics("2401.00001", [], rules)
    assert scholar.score_number(r"$\mathbf{89.5}$") == 89.5
    assert scholar.score_number("80 ± 2") is None


def test_qasper_answer_categories_hierarchy_and_multi_paragraph_evidence():
    papers = synthetic_qasper()
    records = qasper.qa_records(papers)
    assert Counter(r["category"] for r in records) == {k: 8 for k in ["extractive", "abstractive", "boolean", "unanswerable"]}
    assert records[0]["answers"] == ["sparse, dense"]
    markdown, chunks = qasper.paper_chunks("2001.00000", papers["2001.00000"])
    assert "### Training" in markdown
    assert chunks[2]["section_path"] == "Method > Training"
    assert chunks[-1]["section_type"] == "caption"
    ids, unmatched = qasper.match_evidence([chunks[1]["text"] + "\n\n" + chunks[2]["text"],
                                          "FLOAT SELECTED:Figure 1: The architecture."], chunks)
    assert ids == [chunks[i]["chunk_id"] for i in [1, 2, 3]] and unmatched == []
    assert qasper.match_evidence(["Method ::: Training"], chunks) == ([chunks[2]["chunk_id"]], [])
    assert qasper.match_evidence(["Training\nWe train the model."], chunks) == ([chunks[2]["chunk_id"]], [])
    assert qasper.match_evidence(["Missing from source."], chunks) == ([], ["Missing from source."])
    assert qasper.match_evidence([], chunks) == ([], [])


def test_qasper_fixture_build_is_repeatable_and_contract_valid(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "processed"
    archive_path = raw / "qasper" / "qasper-train-dev-v0.3.tgz"
    archive_path.parent.mkdir(parents=True)
    body = json.dumps(synthetic_qasper()).encode()
    with tarfile.open(archive_path, "w:gz") as archive:
        member = tarfile.TarInfo("qasper-dev-v0.3.json")
        member.size = len(body)
        archive.addfile(member, io.BytesIO(body))
    stats = qasper.build(raw, out, eval_size=8, dev_size=4)
    checks = all_data.verify_dataset(out / "qasper", ["eval_8.jsonl", "dev_4.jsonl"])
    assert stats["group_overlap"] == stats["qid_overlap"] == 0
    assert stats["eval_questions"] == 8 and stats["dev_questions"] == 4
    assert checks["gold_references_valid"]
    before = (out / "qasper/eval_8.jsonl").read_bytes()
    assert qasper.build(raw, out, eval_size=8, dev_size=4) == stats
    assert (out / "qasper/eval_8.jsonl").read_bytes() == before
    questions = read_jsonl(out / "qasper/eval_8.jsonl")
    for q in questions:
        assert set(q) == QUESTION_KEYS
        if q["is_unanswerable"]:
            assert q["gold_answers"] == ["UNANSWERABLE"] and not q["gold_chunk_ids"]
        else:
            assert q["gold_chunk_ids"] and q["metadata"]["retrieval_eligible"]


def test_hybrid_fixture_build_preserves_table_and_passage_evidence(tmp_path, wiki_table):
    raw, out = tmp_path / "raw", tmp_path / "processed"
    records = []
    for i in range(12):
        tid = f"teams_{i}"
        write_json(raw / "hybridqa/tables_tok" / f"{tid}.json", wiki_table)
        write_json(raw / "hybridqa/request_tok" / f"{tid}.json", {"/wiki/Alpha": "Alpha is a team.", "/wiki/Beta": "Beta is another team."})
        records.append({"question_id": str(i), "question": f"Which team is Alpha {i}?",
                        "table_id": tid, "answer-text": "Alpha",
                        "answer-node": [["Alpha", [0, 0], "/wiki/Alpha", "passage"]]})
    write_json(raw / "hybridqa/dev.traced.json", records)
    stats = hybrid.build(raw, out, eval_size=4, dev_size=2)
    assert stats["group_overlap"] == stats["qid_overlap"] == 0
    assert stats["tables"] == 12 and stats["distractor_tables"] == 6
    assert stats["flattened_chunks"] == stats["chunks"] + 12
    assert all_data.verify_dataset(out / "hybridqa", ["eval_4.jsonl", "dev_tune.jsonl"])["unique_chunk_ids"]
    for q in read_jsonl(out / "hybridqa/eval_4.jsonl"):
        assert q["gold_doc_ids"] == ["/wiki/Alpha"] and len(q["gold_chunk_ids"]) == 1
        assert q["gold_table_ids"] == [q["metadata"]["table_id"]]


def test_jsonl_contract_and_rejected_corruption(tmp_path):
    c = chunk("paper", "Title", "Abstract", "Text", 0)
    q = question("q1", "qasper", "eval_1", "Question?", ["Answer"], docs=["paper"])
    assert set(c) == CHUNK_KEYS and set(q) == QUESTION_KEYS
    for record in [c, q]:
        write_jsonl(tmp_path / "records.jsonl", [record])
        assert read_jsonl(tmp_path / "records.jsonl") == [record]
    for record in [c | {"extra": True}, c | {"section_type": "made_up"},
                   c | {"table_id": 1}, q | {"gold_doc_ids": "paper"},
                   q | {"is_unanswerable": True}, q | {"gold_sql": 1}]:
        with pytest.raises(ValueError):
            validate_record(record)


def test_download_mirror_fallback_checksum_and_cache(tmp_path, monkeypatch):
    calls = []
    class Response:
        content = b"public data"
        def raise_for_status(self):
            pass
    def get(url, **kwargs):
        calls.append(url)
        if "unavailable" in url:
            raise requests.ConnectionError("offline")
        return Response()
    monkeypatch.setattr(requests, "get", get)
    path = download(["https://unavailable", "https://mirror"], tmp_path / "public.json", retries=1)
    assert calls == ["https://unavailable", "https://mirror"]
    source = json.loads(path.with_suffix(".json.source.json").read_text())
    assert source["url"] == "https://mirror" and len(source["sha256"]) == 64
    assert download("https://unused", path) == path and len(calls) == 2
    assert not path.with_suffix(".json.part").exists()


def test_paper_manifest_has_unique_landmark_papers():
    manifest = yaml.safe_load(scholar.MANIFEST.read_text())
    ids = [p["arxiv_id"] for p in manifest["papers"]]
    assert 35 <= len(ids) <= 45 and len(ids) == len(set(ids))
    assert {"2005.11401", "2310.11511", "2405.14831"} <= set(ids)
    assert set(manifest["metric_tables"]) <= set(ids)


PROCESSED = Path("/home/wzh/scholar-harness-rag/data/processed")


@pytest.fixture
def materialized():
    path = PROCESSED / "manifest_stats.json"
    if not path.exists():
        pytest.skip("Shared M1 corpus has not been materialized on this machine")
    return json.loads(path.read_text())


def test_materialized_counts_leakage_references_and_smoke_sql(materialized):
    assert materialized["acceptance_passed"] and materialized["api_spend_rmb"] == 0
    for name, eval_file, dev_file, eval_count, dev_count, group in [
        ("hybridqa", "eval_300.jsonl", "dev_tune.jsonl", 300, 50, "table_id"),
        ("qasper", "eval_180.jsonl", "dev_30.jsonl", 180, 30, "paper_id"),
    ]:
        out = PROCESSED / name
        evaluation, dev = read_jsonl(out / eval_file), read_jsonl(out / dev_file)
        assert (len(evaluation), len(dev)) == (eval_count, dev_count)
        assert not {q["qid"] for q in evaluation} & {q["qid"] for q in dev}
        assert not {q["metadata"][group] for q in evaluation} & {q["metadata"][group] for q in dev}
        assert materialized[name]["qid_overlap"] == materialized[name]["group_overlap"] == 0
        assert all_data.verify_dataset(out, [eval_file, dev_file])["gold_references_valid"]
    qas = read_jsonl(PROCESSED / "qasper/eval_180.jsonl")
    assert {q["answer_type"] for q in qas} == {"extractive", "abstractive", "boolean", "unanswerable"}
    assert len(list((PROCESSED / "qasper/papers_md").glob("*.md"))) >= materialized["qasper"]["papers"]
    counts = materialized["scholar_bench"]["sqlite_rows"]
    assert counts["papers"] >= 30 and counts["metrics_results"] >= 150 and counts["citations"] >= 100
    out = PROCESSED / "scholar_bench"
    assert len(list((out / "papers_md").glob("*.md"))) >= 30
    assert all_data.verify_dataset(out, ["dev_smoke_20.jsonl"])["gold_references_valid"]
    questions = read_jsonl(out / "dev_smoke_20.jsonl")
    assert len(questions) == 20 and Counter(q["metadata"]["qa_kind"] for q in questions) == {"sql": 12, "method_lookup": 4, "cross_source": 4}
    chunks = {c["chunk_id"]: c for c in read_jsonl(out / "chunks.jsonl")}
    with sqlite3.connect(out / "scholar_bench.sqlite") as db:
        for q in questions:
            if q["gold_sql"]:
                expected = q["metadata"].get("sql_answers", q["gold_answers"])
                assert scholar.sql_answers(db, q["gold_sql"]) == expected
            if q["metadata"]["qa_kind"] == "method_lookup":
                assert q["gold_answers"] == [chunks[q["gold_chunk_ids"][0]]["text"]]
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []


def test_materialized_metrics_match_reviewed_canonical_cells(materialized):
    # These values are independently checked against the source tables named
    # in the manifest; they catch column shifts and accidental score changes.
    expected = [
        ("2005.11401", "RAG-Seq.", "Natural Questions", "EM", 44.5),
        ("2007.01282", "Fusion-in-Decoder (large)", "Natural Questions", "EM", 51.4),
        ("2310.11511", r"Our Self-Rag ${}_{\textsc{13b}}$", "PopQA", "accuracy", 55.8),
        ("2401.15884", "Self-CRAG", "PopQA", "accuracy", 61.8),
        ("2401.18059", "RAPTOR / GPT-4 F-1 Match", "QASPER", "F1", 55.7),
        ("2405.14831", "HippoRAG (Contriever)", "2WikiMultiHopQA", "Recall@5", 89.5),
        ("2210.03629", "ReAct", "HotpotQA", "EM", 27.4),
    ]
    with sqlite3.connect(PROCESSED / "scholar_bench/scholar_bench.sqlite") as db:
        for pid, model, dataset, metric, value in expected:
            rows = db.execute("SELECT r.metric_value FROM metrics_results r JOIN models m USING(model_id) JOIN datasets d USING(dataset_id) WHERE r.paper_id=? AND m.model_name=? AND d.dataset_name=? AND r.metric_name=?",
                              (pid, model, dataset, metric)).fetchall()
            assert (value,) in rows
        assert db.execute("SELECT COUNT(*) FROM papers JOIN metrics_results USING(paper_id) JOIN models USING(model_id) JOIN datasets USING(dataset_id)").fetchone()[0] == materialized["scholar_bench"]["sqlite_rows"]["metrics_results"]
