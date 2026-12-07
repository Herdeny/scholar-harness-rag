"""Deterministic contract tests plus a real local CUDA model smoke test."""

import inspect
import json
import re
from time import perf_counter

from fastapi.testclient import TestClient
import numpy as np
import pytest

from scholar_harness.retrieval import (
    BGEM3Encoder, BGEReranker, CRAGRelevanceFilter, ChunkRecord,
    HybridRetrievalService, ScoredChunk, reciprocal_rank_fusion,
)
from scholar_harness.retrieval.server import RemoteHybridRetrievalClient, create_app


def mini_corpus():
    rows = [
        ("rag", "method", "Retrieval augmented generation (RAG) first retrieves relevant external documents from a knowledge corpus. It supplies these documents as evidence in the language model prompt so the generated answer is grounded in external knowledge."),
        ("rag", "method", "Dense retrieval uses normalized document embeddings and nearest neighbor search by cosine similarity. BGE-M3 encodes multilingual passages into 1024 dimensional dense vectors."),
        ("rag", "experiment", "Reciprocal rank fusion (RRF) combines BM25 sparse retrieval ranks and dense retrieval ranks using the sum of reciprocal ranks with a smoothing constant of 60. Recall@5 measures retrieval coverage."),
        ("rag", "experiment", "CRAG evaluates retrieved documents for relevance. It discards irrelevant evidence and requests query rewriting when no relevant evidence remains."),
        ("sql", "method", "SQL SELECT reads rows from a relational database. A WHERE clause restricts records by predicates and JOIN combines tables on shared keys."),
        ("sql", "experiment", "SQL GROUP BY aggregates records. COUNT counts rows and AVG calculates a numeric mean. Read-only SQLite connections prevent database writes."),
        ("attention", "method", "Transformer self-attention computes softmax(QK^T / sqrt(d_k))V. Each token attends to other tokens in the input sequence using query, key and value projections."),
        ("attention", "method", "Multi-head attention runs parallel attention heads and concatenates their outputs. Cross-attention lets decoder queries attend to encoder key and value representations."),
        ("attention", "experiment", "Positional encodings represent token order in a Transformer. Rotary position embeddings rotate query and key vectors according to their positions."),
        ("other", "method", "To cook tomato pasta, boil salted water, cook spaghetti, and simmer tomatoes with olive oil and garlic."),
        ("other", "method", "Garden roses need sunlight and well-drained soil. Water the roots regularly and prune dead branches in spring."),
        ("other", "experiment", "Volcanic eruptions expel magma and ash from the Earth's crust. Basalt forms when lava cools on the surface."),
    ]
    return [ChunkRecord(chunk_id=f"{paper}#c{index:02d}", paper_id=paper,
                        title="Scientific notes", section_path=f"{section.title()} > {paper}",
                        section_type=section, chunk_index=index, text=text,
                        metadata={"source": "test"})
            for index, (paper, section, text) in enumerate(rows, 1)]


class TinyEncoder:
    cache_key = "deterministic-topics-v1"
    vocabulary = ["retrieval", "rag", "sql", "attention", "transformer", "pasta", "roses", "volcanic", "scientific"]

    def __init__(self):
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        return np.array([[1.0] + [float(word in text.lower()) for word in self.vocabulary]
                         for text in texts], dtype=np.float32)


class TinyReranker:
    def __init__(self, constant=None):
        self.constant = constant
        self.calls = 0

    def score(self, query, texts):
        self.calls += 1
        words = set(re.findall(r"\w+", query.lower()))
        return [self.constant if self.constant is not None else
                (0.9 if words.intersection(re.findall(r"\w+", text.lower())) else 0.03)
                for text in texts]


def write_corpus(path, chunks):
    path.write_text("\n".join(chunk.model_dump_json() for chunk in chunks) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def service(tmp_path):
    source = write_corpus(tmp_path / "chunks.jsonl", mini_corpus())
    return HybridRetrievalService(TinyEncoder(), TinyReranker()).build_or_load(source, tmp_path / "index")


@pytest.mark.parametrize("query", [
    "Recall@5", "BGE-M3: a+b/c (2024)", r"$L_{ce} = -\sum y \log \hat{y}$",
    '"quoted" "unterminated', "AND OR NOT", "NEAR(x y)", "doc:2401.15884#c12",
    "lambda=0.5 100% @field", "", "$$%+-=()@", "中文检索：注意力", "x' OR 1=1 --",
])
def test_fts_scientific_query_sanitizer(service, query):
    result = service.search_docs(query, mode="bm25_only", top_k=12)
    assert result.mode == "bm25_only"
    scores = [hit.bm25_score for hit in result.hits]
    assert scores == sorted(scores, reverse=True)
    assert all(score >= 0 for score in scores)


def test_fts_or_fallback_and_boolean_literals(service):
    assert service.sparse.search("retrieval impossibleword")
    assert not service.sparse.search("$@%")
    chunk = mini_corpus()[0].model_copy(update={"text": "AND OR NOT NEAR are literal scientific labels"})
    service.sparse.build([chunk])
    assert service.sparse.search("AND OR NOT")[0].chunk_id == chunk.chunk_id


@pytest.mark.parametrize("mode", ["bm25_only", "dense_only", "hybrid_no_rerank", "hybrid_rerank"])
@pytest.mark.parametrize("paper_ids,section_types", [(["rag"], ["method"]), (["other"], ["experiment"]),
    (None, ["method"]), (["sql"], None), ([], None), (None, []), (["missing"], None)])
def test_metadata_filters(service, mode, paper_ids, section_types):
    result = service.search_docs("scientific", paper_ids, section_types, top_k=12, mode=mode)
    expected = {chunk.chunk_id for chunk in mini_corpus()
                if (paper_ids is None or chunk.paper_id in paper_ids)
                and (section_types is None or chunk.section_type in section_types)}
    assert {hit.chunk_id for hit in result.hits} == expected
    assert not result.filtered_out
    assert result.low_confidence_signal == (not expected)
    assert result.total_latency_ms >= sum(result.stage_latencies_ms.values())


def test_dense_filtered_recall_and_ties(service):
    result = service.search_docs("retrieval", ["other"], ["experiment"], top_k=1, mode="dense_only")
    assert [hit.chunk_id for hit in result.hits] == ["other#c12"]
    hits = service.dense.search("scientific", top_k=12)
    for left, right in zip(hits, hits[1:]):
        if left.dense_score == right.dense_score:
            assert left.chunk_id < right.chunk_id


def test_rrf_math_ranks_and_tie_breaks():
    a, b = mini_corpus()[:2]
    bm25 = [ScoredChunk(**a.model_dump(), final_score=3, bm25_score=3, bm25_rank=1),
            ScoredChunk(**b.model_dump(), final_score=2, bm25_score=2, bm25_rank=2)]
    dense = [ScoredChunk(**b.model_dump(), final_score=0.9, dense_score=0.9, dense_rank=1),
             ScoredChunk(**a.model_dump(), final_score=0.8, dense_score=0.8, dense_rank=2)]
    hits = reciprocal_rank_fusion(bm25, dense)
    assert [hit.chunk_id for hit in hits] == [a.chunk_id, b.chunk_id]
    assert hits[0].rrf_score == pytest.approx(1 / 61 + 1 / 62)
    assert (hits[0].bm25_rank, hits[0].dense_rank) == (1, 2)
    assert (hits[0].bm25_score, hits[0].dense_score) == (3, 0.8)
    weighted = reciprocal_rank_fusion(bm25, dense, bm25_weight=2, dense_weight=0.5, top_n=1)
    assert weighted[0].final_score == pytest.approx(2 / 61 + 0.5 / 62)
    assert bm25[0].rrf_score is None


def test_crag_grades_boundaries_and_drops():
    chunks = mini_corpus()[:4]
    hits = [ScoredChunk(**chunk.model_dump(), final_score=score, rerank_score=score)
            for chunk, score in zip(chunks, [0.9, 0.55, 0.15, 0.149])]
    kept, dropped, low, hint = CRAGRelevanceFilter().apply(hits)
    assert [hit.relevance_grade for hit in kept] == ["high", "high", "ambiguous"]
    assert dropped[0].reason == "below_crag_low_threshold"
    assert dropped[0].score == 0.149
    assert not low and hint is None
    assert hits[-1].relevance_grade == "ungraded"


def test_all_low_and_empty_results(service):
    service.reranker = TinyReranker(constant=0.01)
    result = service.search_docs("retrieval", candidate_k=12)
    assert not result.hits and len(result.filtered_out) == 12
    assert result.low_confidence_signal and "grep_docs" in result.rewrite_hint
    empty = service.search_docs("retrieval", paper_ids=["missing"])
    assert empty.low_confidence_signal and empty.rewrite_hint
    assert not empty.filtered_out


def test_ablations_do_not_call_unused_models(service):
    encoder, reranker = service.encoder, service.reranker
    initial = encoder.calls
    service.search_docs("retrieval", mode="bm25_only")
    assert encoder.calls == initial and reranker.calls == 0
    for mode in ["dense_only", "hybrid_no_rerank"]:
        result = service.search_docs("retrieval", mode=mode)
        assert all(hit.rerank_score is None and hit.relevance_grade == "ungraded" for hit in result.hits)
    assert reranker.calls == 0
    result = service.search_docs("scientific", mode="dense_only", enable_crag=True)
    assert reranker.calls == 1 and all(hit.relevance_grade == "high" for hit in result.hits)
    service.search_docs("retrieval", enable_crag=False)
    assert reranker.calls == 2  # Reranking remains enabled independently of CRAG.


def test_persist_reload_alias_and_source_change(tmp_path):
    chunks = mini_corpus()
    source = write_corpus(tmp_path / "flattened_chunks.jsonl", chunks)
    index_dir = tmp_path / "index"
    original = HybridRetrievalService(TinyEncoder(), TinyReranker()).build_or_load(source, index_dir)
    encoder = TinyEncoder()
    loaded = HybridRetrievalService(encoder, TinyReranker()).build_or_load(source, index_dir)
    assert encoder.calls == 0
    assert original.search_docs("retrieval").hits == loaded.search_docs("retrieval").hits
    assert {path.name for path in index_dir.iterdir()} == {"fts_index.sqlite", "dense.faiss", "chunk_ids.json", "index_meta.json"}
    alias = chunks[0].model_dump()
    alias["doc_id"] = alias.pop("paper_id")
    source.write_text(json.dumps(alias) + "\n", encoding="utf-8")
    loaded.build_or_load(source, index_dir)
    assert len(loaded.dense.chunks) == 1
    assert loaded.dense.chunks[0].paper_id == "rag"
    (index_dir / "dense.faiss").unlink()
    loaded.build_or_load(source, index_dir)
    assert (index_dir / "dense.faiss").exists()


def test_empty_corpus_and_duplicate_ids(tmp_path):
    source = write_corpus(tmp_path / "chunks.jsonl", [])
    service = HybridRetrievalService(TinyEncoder(), TinyReranker()).build_or_load(source, tmp_path / "index")
    assert service.search_docs("anything").low_confidence_signal
    chunk = mini_corpus()[0]
    write_corpus(source, [chunk, chunk])
    with pytest.raises(ValueError, match="unique"):
        service.build_or_load(source, tmp_path / "index")


def test_progressive_reading_and_grep(service):
    assert [c.chunk_id for c in service.read_doc_window("rag", "rag#c02")] == ["rag#c01", "rag#c02", "rag#c03", "rag#c04"]
    assert len(service.read_doc_window("rag", "rag#c01", before=9, after=0)) == 1
    assert service.read_doc_window("sql", "rag#c01") == []
    sections = service.list_paper_sections("rag")
    assert [row["section_type"] for row in sections] == ["method", "experiment"]
    assert [row["chunk_count"] for row in sections] == [2, 2]
    assert service.list_paper_sections("missing") == []
    assert service.grep_docs("Recall@5")[0].chunk_id == "rag#c03"
    assert len(service.grep_docs(r"SELECT|GROUP BY", ["sql"], is_regex=True)) == 2
    assert len(service.grep_docs("retrieval", max_hits=1)) == 1
    assert service.grep_docs("SQL", paper_ids=[]) == []
    with pytest.raises(ValueError, match="regular expression"):
        service.grep_docs("[", is_regex=True)


def test_fastapi_endpoints_and_validation(service):
    with TestClient(create_app(service)) as client:
        assert client.get("/health").json() == {"status": "ok", "chunks": 12}
        result = client.post("/search", json={"query": "retrieval", "mode": "hybrid_rerank"})
        assert result.status_code == 200 and result.json()["hits"]
        assert client.post("/grep", json={"pattern": "Recall@5"}).json()[0]["chunk_id"] == "rag#c03"
        assert len(client.get("/window", params={"paper_id": "rag", "chunk_id": "rag#c02"}).json()) == 4
        assert len(client.get("/sections", params={"paper_id": "rag"}).json()) == 2
        assert client.post("/search", json={"query": "x", "mode": "invalid"}).status_code == 422
        assert client.post("/search", json={"query": "x", "top_k": 0}).status_code == 422
        assert client.post("/grep", json={"pattern": "[", "is_regex": True}).status_code == 422
        assert client.get("/window", params={"paper_id": "rag", "chunk_id": "rag#c02", "before": -1}).status_code == 422
    with TestClient(create_app()) as client:
        assert client.get("/health").status_code == 503


def test_remote_client_contract(service, monkeypatch):
    # Exercise JSON serialization/parsing against the real app in-process.
    from scholar_harness.retrieval import server

    with TestClient(create_app(service)) as client:
        def transport(request, timeout):
            from io import BytesIO
            from urllib.parse import urlsplit

            parts = urlsplit(request.full_url)
            response = client.request(request.get_method(), parts.path + ("?" + parts.query if parts.query else ""),
                                      content=request.data, headers=dict(request.headers))
            assert response.status_code == 200
            return BytesIO(response.content)

        monkeypatch.setattr(server, "urlopen", transport)
        remote = RemoteHybridRetrievalClient("http://localhost")
        assert inspect.signature(remote.search_docs) == inspect.signature(service.search_docs)
        assert remote.search_docs("scientific", ["rag"], ["method"]).hits
        assert remote.grep_docs("Recall@5")[0].chunk_id == "rag#c03"
        assert len(remote.read_doc_window("rag", "rag#c02")) == 4
        assert len(remote.list_paper_sections("rag")) == 2


def test_reranker_resolution_prefers_offline_cache(monkeypatch):
    import huggingface_hub
    from scholar_harness.retrieval.reranker import resolve_reranker_path

    calls = []

    def cached(repo_id, **kwargs):
        calls.append(kwargs)
        return "/cached/reranker"

    monkeypatch.setattr(huggingface_hub, "snapshot_download", cached)
    assert resolve_reranker_path("BAAI/bge-reranker-v2-m3") == "/cached/reranker"
    assert calls == [{"local_files_only": True}]


def test_reranker_sigmoid_once():
    class LogitModel:
        def predict(self, pairs, **kwargs):
            import torch

            assert isinstance(kwargs["activation_fn"], torch.nn.Identity)
            return np.array([-1000, 0, 2, 1000])

    reranker = BGEReranker(device="cpu")
    reranker._model = LogitModel()
    assert reranker.score("query", ["a", "b", "c", "d"]) == pytest.approx([0, 0.5, 0.880797, 1])


def test_gpu_bge_m3_and_reranker_smoke(tmp_path, record_property):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("Real BGE smoke requires a CUDA GPU")
    start = perf_counter()
    source = write_corpus(tmp_path / "chunks.jsonl", mini_corpus())
    encoder = BGEM3Encoder(device="cuda:0")
    reranker = BGEReranker(device="cuda:0")
    service = HybridRetrievalService(encoder, reranker).build_or_load(source, tmp_path / "index")
    query = "How does retrieval augmented generation ground an answer in external evidence before generation?"
    result = service.search_docs(query, top_k=12, candidate_k=12)
    assert result.hits[0].chunk_id == "rag#c01"
    assert result.hits[0].rerank_score >= 0.55
    assert {"other#c10", "other#c11", "other#c12"} <= {hit.chunk_id for hit in result.filtered_out}
    assert result.hits[0].bm25_rank and result.hits[0].dense_rank
    assert service.dense.index.d == 1024
    assert next(encoder._model.parameters()).dtype == torch.float16
    assert next(reranker._model.parameters()).dtype == torch.float16
    loaded = HybridRetrievalService(encoder, reranker).build_or_load(source, tmp_path / "index")
    reloaded_result = loaded.search_docs(query, top_k=12, candidate_k=12)
    assert [hit.chunk_id for hit in reloaded_result.hits] == [hit.chunk_id for hit in result.hits]
    assert [hit.rerank_score for hit in reloaded_result.hits] == pytest.approx([hit.rerank_score for hit in result.hits], abs=1e-5)
    evidence = {"gpu": torch.cuda.get_device_name(0), "elapsed_seconds": perf_counter() - start,
                "search_latency_ms": result.total_latency_ms, "stage_latencies_ms": result.stage_latencies_ms,
                "retained_scores": {hit.chunk_id: hit.rerank_score for hit in result.hits},
                "filtered_scores": {hit.chunk_id: hit.score for hit in result.filtered_out}}
    record_property("gpu_smoke", json.dumps(evidence))
    print("GPU_SMOKE " + json.dumps(evidence))
