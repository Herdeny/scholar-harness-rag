"""Validated YAML configuration with explicit environment overrides."""

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field


class OffPeakConfig(BaseModel):
    timezone: str = "Asia/Shanghai"
    start_hhmm: str = "00:30"
    end_hhmm: str = "08:30"


class BudgetConfig(BaseModel):
    total_project_budget_rmb: float = Field(default=300.0, gt=0, le=300, allow_inf_nan=False)
    per_run_budget_rmb: float = Field(default=20.0, gt=0, allow_inf_nan=False)
    peak_smoke_budget_rmb: float = Field(default=2.0, ge=0, allow_inf_nan=False)
    peak_max_requests: int = Field(default=5, ge=0)


class LLMConfig(BaseModel):
    provider: str = "local_vllm"
    providers: dict[str, dict[str, Any]] = Field(default_factory=lambda: {
        "local_vllm": {"base_url": "http://127.0.0.1:8000/v1", "model": "Qwen/Qwen2.5-7B-Instruct"},
        "deepseek_api": {"base_url": "https://api.deepseek.com/v1", "model": "deepseek-chat"},
        "mock": {"model": "mock"},
    })
    temperature: float = 0.0
    max_tokens: int = Field(default=2048, gt=0)
    max_retries: int = Field(default=3, ge=1)
    timeout_sec: float = Field(default=60.0, gt=0)
    cache_path: str = ".llm_cache/responses.sqlite3"
    ledger_path: str = ".llm_cache/spend_ledger.jsonl"


class RetrievalConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    top_k: int = 5
    rrf_k: int = 60
    crag_high_threshold: float = 0.65
    crag_low_threshold: float = 0.25
    embedding_model: str = "BAAI/bge-m3"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    embedding_device: str = "cuda:0"
    rerank_device: str = "cuda:0"


class HarnessConfig(BaseModel):
    max_tool_steps: int = 12
    max_subagents: int = 3
    max_question_tokens: int = 16000
    compression_threshold_tokens: int = 10000
    recent_observation_turns: int = 1
    loop_repeat_limit: int = 3
    sql_max_rows: int = 200
    sql_timeout_sec: float = 5.0


class ScholarConfig(BaseModel):
    llm: LLMConfig = Field(default_factory=LLMConfig)
    off_peak: OffPeakConfig = Field(default_factory=OffPeakConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    pricing: dict[str, Any] = Field(default_factory=dict)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    harness: HarnessConfig = Field(default_factory=HarnessConfig)


def load_config(path: str | Path | None = None) -> ScholarConfig:
    data = {} if path is None else yaml.safe_load(Path(path).read_text()) or {}
    config = ScholarConfig.model_validate(data)
    budget = config.budget.model_dump()
    for env, key in [("SCHOLAR_TOTAL_BUDGET_RMB", "total_project_budget_rmb"),
                     ("SCHOLAR_PER_RUN_BUDGET_RMB", "per_run_budget_rmb")]:
        if env in os.environ:
            budget[key] = float(os.environ[env])
    config.budget = BudgetConfig.model_validate(budget)
    for provider, key, env in [
        ("deepseek_api", "base_url", "DEEPSEEK_BASE_URL"),
        ("local_vllm", "base_url", "LOCAL_VLLM_BASE_URL"),
        ("local_vllm", "model", "LOCAL_VLLM_MODEL"),
    ]:
        if env in os.environ:
            config.llm.providers.setdefault(provider, {})[key] = os.environ[env]
    config.retrieval.embedding_device = os.getenv("EMBEDDING_DEVICE", config.retrieval.embedding_device)
    config.retrieval.rerank_device = os.getenv("RERANK_DEVICE", config.retrieval.rerank_device)
    return config
