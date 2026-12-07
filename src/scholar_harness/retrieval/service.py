"""One local entry point for retrieval, ablations, and progressive reading."""

import hashlib
import json
from pathlib import Path
import sqlite3
from time import perf_counter

from .bm25_fts import BM25FTSIndex
from .crag_filter import CRAGRelevanceFilter
from .dense_bge import BGEM3Encoder, FaissDenseIndex
from .reranker import BGEReranker
from .rrf import reciprocal_rank_fusion
from .types import ChunkRecord, SearchDocsResult


class HybridRetrievalService:
    """Inject encoder/reranker instances for tests; defaults load GPU models lazily.

    ``enable_crag=None`` enables CRAG only for hybrid_rerank. An explicit True
    requests calibrated cross-encoder grading in any mode, preserving the
    mode's ranking unless hybrid_rerank is selected. Build/load before serving;
    rebuilding an index while it is serving requests is not supported.
    """

    def __init__(self, encoder=None, reranker=None, crag_filter=None):
        self.encoder = encoder if encoder is not None else BGEM3Encoder()
        self.reranker = reranker if reranker is not None else BGEReranker()
        self.crag_filter = crag_filter if crag_filter is not None else CRAGRelevanceFilter()
        self.sparse = None
        self.dense = None

    def build_or_load(self, chunks_jsonl_path, index_dir, force_rebuild=False):
        """Load matching persisted indexes, rebuilding when source/model changes."""
        source = Path(chunks_jsonl_path)
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        index_dir = Path(index_dir)
        self.sparse = BM25FTSIndex(index_dir)
        self.dense = FaissDenseIndex(index_dir, self.encoder)
        manifest = index_dir / "index_meta.json"
        if not force_rebuild and manifest.exists() and self.sparse.path.exists():
            try:
                meta = json.loads(manifest.read_text(encoding="utf-8"))
                if (meta["source_sha256"] == digest and meta["encoder_key"] == self.dense.encoder_key
                        and meta["format_version"] == 1):
                    self.dense.load(self.sparse.all_chunks())
                    return self
            except (OSError, ValueError, KeyError, RuntimeError, sqlite3.DatabaseError):
                # Incomplete or incompatible persistence is rebuilt from source.
                pass
        with source.open(encoding="utf-8") as stream:
            chunks = [ChunkRecord.model_validate_json(line) for line in stream if line.strip()]
        # Remove the completion marker before mutating either persistent index.
        manifest.unlink(missing_ok=True)
        self.sparse.build(chunks)
        self.dense.build(chunks, source_sha256=digest)
        return self

    def search_docs(self, query, paper_ids=None, section_types=None, top_k=5,
                    candidate_k=25, mode="hybrid_rerank", enable_crag=None) -> SearchDocsResult:
        start = perf_counter()
        latencies = {}
        counts = {"bm25": 0, "dense": 0, "fused": 0, "reranked": 0}
        candidate_k = max(top_k, candidate_k)
        bm25_hits, dense_hits = [], []
        if mode != "dense_only":
            stage = perf_counter()
            bm25_hits = self.sparse.search(query, candidate_k, paper_ids, section_types)
            latencies["bm25"] = (perf_counter() - stage) * 1000
            counts["bm25"] = len(bm25_hits)
        if mode != "bm25_only":
            stage = perf_counter()
            dense_hits = self.dense.search(query, candidate_k, paper_ids, section_types)
            latencies["dense"] = (perf_counter() - stage) * 1000
            counts["dense"] = len(dense_hits)
        if mode.startswith("hybrid"):
            stage = perf_counter()
            hits = reciprocal_rank_fusion(bm25_hits, dense_hits, top_n=candidate_k)
            latencies["rrf"] = (perf_counter() - stage) * 1000
            counts["fused"] = len(hits)
        else:
            hits = bm25_hits if mode == "bm25_only" else dense_hits
        use_crag = (mode == "hybrid_rerank" if enable_crag is None else enable_crag) and self.crag_filter.enabled
        if hits and (mode == "hybrid_rerank" or use_crag):
            stage = perf_counter()
            scores = list(self.reranker.score(query, [self.dense.document_text(hit) for hit in hits]))
            for hit, score in zip(hits, scores):
                hit.rerank_score = float(score)
                if mode == "hybrid_rerank":
                    hit.final_score = float(score)
            if mode == "hybrid_rerank":
                hits.sort(key=lambda hit: (-hit.final_score, hit.chunk_id))
            counts["reranked"] = len(hits)
            latencies["rerank"] = (perf_counter() - stage) * 1000
        stage = perf_counter()
        hits, dropped, low_confidence, hint = self.crag_filter.apply(hits, enabled=use_crag)
        latencies["crag"] = (perf_counter() - stage) * 1000
        counts.update(filtered_out=len(dropped), returned=min(top_k, len(hits)))
        return SearchDocsResult(query=query, mode=mode, hits=hits[:top_k], filtered_out=dropped,
            low_confidence_signal=low_confidence, rewrite_hint=hint, candidate_counts=counts,
            stage_latencies_ms=latencies, total_latency_ms=(perf_counter() - start) * 1000)

    def grep_docs(self, pattern, paper_ids=None, is_regex=False, max_hits=20):
        return self.sparse.grep_docs(pattern, paper_ids, is_regex, max_hits)

    def read_doc_window(self, paper_id, chunk_id, before=1, after=2):
        return self.sparse.read_doc_window(paper_id, chunk_id, before, after)

    def list_paper_sections(self, paper_id):
        return self.sparse.list_paper_sections(paper_id)
