"""统一配置入口：先验证 YAML，再用明确列出的环境变量覆盖模型端点和设备。"""

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field


class LLMConfig(BaseModel):
    """模型后端与生成参数；本地、云端和 mock 共用同一套客户端配置。"""
    provider: str = "local_vllm"
    providers: dict[str, dict[str, Any]] = Field(default_factory=lambda: {
        "local_vllm": {"base_url": "http://127.0.0.1:8000/v1", "model": "Qwen/Qwen2.5-7B-Instruct"},
        "deepseek_api": {"base_url": "https://api.deepseek.com/v1", "model": "deepseek-chat"},
        "mock": {"model": "mock"},
    })
    temperature: float = 0.0
    max_tokens: int = 2048
    max_retries: int = 3
    timeout_sec: float = 60.0
    cache_path: str = ".llm_cache/responses.sqlite3"


class RetrievalConfig(BaseModel):
    """检索模型、设备与融合/过滤阈值；允许 YAML 保留其他检索扩展项。"""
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
    """工具循环与只读 SQL 的运行参数，供后续 Harness 和基线复用。"""
    max_tool_steps: int = 12
    max_subagents: int = 3
    max_question_tokens: int = 16000
    compression_threshold_tokens: int = 10000
    recent_observation_turns: int = 1
    loop_repeat_limit: int = 3
    sql_max_rows: int = 200
    sql_timeout_sec: float = 5.0


class ScholarConfig(BaseModel):
    """聚合模型、费率、检索与 Harness 配置；嵌套模型各自提供默认值。"""
    llm: LLMConfig = LLMConfig()
    pricing: dict[str, Any] = Field(default_factory=dict)
    retrieval: RetrievalConfig = RetrievalConfig()
    harness: HarnessConfig = HarnessConfig()


def load_dotenv_file(path: str | Path = ".env") -> None:
    """依次读取当前目录和仓库根目录的环境文件；已有环境变量优先，绝不输出密钥。"""
    for source in dict.fromkeys([Path(path), Path(__file__).resolve().parents[2] / path]):
        if not source.is_file():
            continue
        for line in source.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = (part.strip() for part in line.split("=", 1))
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            if key:
                os.environ.setdefault(key, value)


def load_config(path: str | Path | None = None) -> ScholarConfig:
    """读取可选 YAML 并验证结构；环境变量只覆盖此处列出的端点、模型和设备。"""
    load_dotenv_file()
    data = {} if path is None else yaml.safe_load(Path(path).read_text()) or {}
    config = ScholarConfig.model_validate(data)
    # 只覆盖明确列出的变量，密钥仍由客户端从环境读取，不写入配置对象。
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
