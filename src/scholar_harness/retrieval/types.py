"""Shared retrieval records and injectable inference contracts."""

from typing import Any, Literal, Protocol, Sequence, runtime_checkable

import numpy as np
from pydantic import AliasChoices, BaseModel, ConfigDict, Field


class ChunkRecord(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    chunk_id: str
    paper_id: str = Field(validation_alias=AliasChoices("paper_id", "doc_id"))
    title: str = ""
    section_path: str = ""
    section_type: str = ""
    chunk_index: int = 0
    text: str
    table_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScoredChunk(ChunkRecord):
    final_score: float
    bm25_score: float | None = None
    bm25_rank: int | None = None
    dense_score: float | None = None
    dense_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    relevance_grade: Literal["high", "ambiguous", "low", "ungraded"] = "ungraded"


class FilteredChunkInfo(BaseModel):
    chunk_id: str
    paper_id: str
    section_path: str
    score: float
    reason: str


class SearchDocsResult(BaseModel):
    query: str
    mode: str
    hits: list[ScoredChunk] = Field(default_factory=list)
    filtered_out: list[FilteredChunkInfo] = Field(default_factory=list)
    low_confidence_signal: bool = False
    rewrite_hint: str | None = None
    candidate_counts: dict[str, int] = Field(default_factory=dict)
    stage_latencies_ms: dict[str, float] = Field(default_factory=dict)
    total_latency_ms: float = 0.0


@runtime_checkable
class DenseEncoderProtocol(Protocol):
    """Return one finite vector per text; the index normalizes vectors itself.

    Implementations should expose a stable ``cache_key`` when their embedding
    configuration can change. Otherwise the qualified class name is used.
    """

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


@runtime_checkable
class CrossEncoderRerankerProtocol(Protocol):
    """Return sigmoid probabilities, in input order, without reordering texts."""

    def score(self, query: str, texts: Sequence[str]) -> Sequence[float]: ...
