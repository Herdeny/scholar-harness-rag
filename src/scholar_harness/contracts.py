"""数据构建、检索、SQL 与评测共用的交换结构。

列表和字典使用 default_factory，每条记录都有独立容器，避免实例间串数据。"""

from typing import Any

from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    """保留文献、章节、块顺序与可选表格关联的最小文档单元。"""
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
    """在原文块上附加检索分数及来源，方便回答引用和检索诊断。"""
    score: float = 0.0
    sparse_score: float | None = None
    dense_score: float | None = None
    rerank_score: float | None = None
    source: str = "hybrid"


class RetrievalResponse(BaseModel):
    """同时返回保留命中、过滤命中与低置信信号，提示上层是否改写查询。"""
    query: str = ""
    hits: list[SearchHit] = Field(default_factory=list)
    filtered_out: list[SearchHit] = Field(default_factory=list)
    low_confidence_signal: bool = False
    rewrite_hint: str | None = None
    latency_ms: float = 0.0


class SQLColumnInfo(BaseModel):
    """单列的名称、类型、约束和默认值，来自 SQLite 表结构。"""
    name: str
    type: str = ""
    not_null: bool = False
    primary_key: bool = False
    default_value: Any = None


class SQLTableSchema(BaseModel):
    """表结构及少量样例行，帮助模型生成 SQL 或修复列名与值格式。"""
    table_name: str
    columns: list[SQLColumnInfo] = Field(default_factory=list)
    row_count: int = 0
    create_sql: str = ""
    sample_rows: list[dict[str, Any]] = Field(default_factory=list)


class SQLQueryResult(BaseModel):
    """统一承载查询行、截断标记、错误诊断及自愈所需的结构上下文。"""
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
    """标准评测问题：金标准答案、证据 ID 与可选 SQL 共用同一契约。"""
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
    """单题预测与测量记录；元数据可保留步骤轨迹和基线特有指标。"""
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
    """记录一次响应的 Token、费用和请求标识；本地缓存回放的新增费用为零。"""
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    # 这里是云端前缀缓存的 Token 统计；cached 字段则表示本地磁盘响应回放。
    prompt_cache_hit_tokens: int = 0
    prompt_cache_miss_tokens: int = 0
    cost_rmb: float = 0.0
    cached: bool = False
    timestamp: str = ""
    request_id: str = ""
