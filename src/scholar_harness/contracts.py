"""Canonical interchange schemas; defaults never share mutable state."""

from typing import Any

from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    chunk_id: str
    paper_id: str
    title: str = ""
    section_path: str = ""
    section_type: str = "other"
    chunk_index: int = 0
    text: str
    table_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchHit(DocumentChunk):
    score: float = 0.0
    sparse_score: float | None = None
    dense_score: float | None = None
    rerank_score: float | None = None
    source: str = "hybrid"


class RetrievalResponse(BaseModel):
    query: str = ""
    hits: list[SearchHit] = Field(default_factory=list)
    filtered_out: list[SearchHit] = Field(default_factory=list)
    low_confidence_signal: bool = False
    rewrite_hint: str | None = None
    latency_ms: float = 0.0


class SQLColumnInfo(BaseModel):
    name: str
    type: str = ""
    not_null: bool = False
    primary_key: bool = False
    default_value: Any = None


class SQLTableSchema(BaseModel):
    table_name: str
    columns: list[SQLColumnInfo] = Field(default_factory=list)
    row_count: int = 0
    create_sql: str = ""
    sample_rows: list[dict[str, Any]] = Field(default_factory=list)


class SQLQueryResult(BaseModel):
    ok: bool
    sql: str
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    error_type: str | None = None
    error_message: str | None = None
    diagnostic_hint: str | None = None
    schema_context: list[SQLTableSchema] = Field(default_factory=list)
    latency_ms: float = 0.0


class EvalQuestion(BaseModel):
    qid: str
    dataset: str
    split: str
    question: str
    gold_answers: list[str]
    answer_type: str = "extractive"
    is_unanswerable: bool = False
    gold_doc_ids: list[str] = Field(default_factory=list)
    gold_chunk_ids: list[str] = Field(default_factory=list)
    gold_table_ids: list[str] = Field(default_factory=list)
    gold_sql: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvalPrediction(BaseModel):
    qid: str
    answer: str = ""
    baseline: str = ""
    provider: str = ""
    model: str = ""
    citations: list[str] = Field(default_factory=list)
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    sql: str | None = None
    is_unanswerable: bool = False
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_rmb: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class LLMUsageRecord(BaseModel):
    provider: str
    model: str
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    prompt_cache_hit_tokens: int = Field(default=0, ge=0)
    prompt_cache_miss_tokens: int = Field(default=0, ge=0)
    cost_rmb: float = Field(default=0.0, ge=0)
    cached: bool = False
    timestamp: str = ""
    request_id: str = ""


class BudgetSnapshot(BaseModel):
    cumulative_rmb: float = 0.0
    run_rmb: float = 0.0
    reserved_rmb: float = 0.0
    total_project_budget_rmb: float = 300.0
    per_run_budget_rmb: float = 20.0
    peak_requests: int = 0
    peak_spend_rmb: float = 0.0
