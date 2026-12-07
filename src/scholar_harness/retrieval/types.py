"""检索链共用的数据结构：原文块、各阶段分数、过滤原因与耗时。"""

from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field


class ChunkRecord(BaseModel):
    """保留章节和块顺序的原文记录；输入兼容 paper_id 或旧字段 doc_id。"""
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
    """保留每路召回排名、融合/精排分数与相关性等级，final_score 表示当前排序依据。"""
    final_score: float
    bm25_score: float | None = None
    bm25_rank: int | None = None
    dense_score: float | None = None
    dense_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    relevance_grade: Literal["high", "ambiguous", "low", "ungraded"] = "ungraded"


class FilteredChunkInfo(BaseModel):
    """记录被 CRAG 丢弃的块及原因，便于轨迹回放而无需重复返回全文。"""
    chunk_id: str
    paper_id: str
    section_path: str
    score: float
    reason: str


class SearchDocsResult(BaseModel):
    """返回 Top-K 命中、过滤记录、改写信号及各阶段候选数和毫秒耗时。"""
    query: str
    mode: str
    hits: list[ScoredChunk] = Field(default_factory=list)
    filtered_out: list[FilteredChunkInfo] = Field(default_factory=list)
    low_confidence_signal: bool = False
    rewrite_hint: str | None = None
    candidate_counts: dict[str, int] = Field(default_factory=dict)
    stage_latencies_ms: dict[str, float] = Field(default_factory=dict)
    total_latency_ms: float = 0.0
