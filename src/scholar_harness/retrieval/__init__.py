"""Local hybrid retrieval with injectable inference and no import-time GPU use."""

from .bm25_fts import BM25FTSIndex, sanitize_fts_query
from .crag_filter import CRAGRelevanceFilter
from .dense_bge import BGEM3Encoder, FaissDenseIndex
from .reranker import BGEReranker
from .rrf import reciprocal_rank_fusion
from .service import HybridRetrievalService
from .types import (
    ChunkRecord, CrossEncoderRerankerProtocol, DenseEncoderProtocol,
    FilteredChunkInfo, ScoredChunk, SearchDocsResult,
)

__all__ = [
    "BM25FTSIndex", "BGEM3Encoder", "BGEReranker", "CRAGRelevanceFilter",
    "ChunkRecord", "CrossEncoderRerankerProtocol", "DenseEncoderProtocol",
    "FaissDenseIndex", "FilteredChunkInfo", "HybridRetrievalService",
    "ScoredChunk", "SearchDocsResult", "reciprocal_rank_fusion", "sanitize_fts_query",
]
