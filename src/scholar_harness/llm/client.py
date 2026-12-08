"""统一调用本地、云端与离线模型，复用磁盘缓存并记录 Token 与费用。"""

import asyncio
import os
import uuid
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

from openai import APIConnectionError, APIStatusError, DefaultHttpxClient, OpenAI
from pydantic import BaseModel, Field
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential

from scholar_harness.config import ScholarConfig, load_config
from scholar_harness.contracts import LLMUsageRecord
from scholar_harness.llm.cache import LLMDiskCache
from scholar_harness.llm.pricing import TokenPricing, estimate_input_tokens


class LLMResponse(BaseModel):
    """统一响应：正文、工具调用、原始载荷和本次调用的新增费用。"""
    content: str = ""
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    model: str = ""
    usage: LLMUsageRecord
    cached: bool = False
    cost_rmb: float = 0.0
    payload: dict[str, Any] = Field(default_factory=dict)


def _transient(exc: BaseException) -> bool:
    """只重试连接错误、限流及常见临时状态码；参数等永久错误直接抛出。"""
    return isinstance(exc, APIConnectionError) or (
        isinstance(exc, APIStatusError) and (exc.status_code in {408, 409, 429} or exc.status_code >= 500)
    )


class UnifiedLLMClient:
    """缓存优先的 OpenAI-compatible 客户端，支持本地、云端及可编排 mock。"""
    def __init__(self, provider: str | None = None, model: str | None = None, *,
                 config: ScholarConfig | None = None, cache: LLMDiskCache | None = None,
                 mock_handler: Callable[..., Any] | None = None,
                 scripted_responses: Iterable[str | dict] | None = None,
                 sdk_client: Any = None):
        """解析后端和模型，注入缓存或测试替身；SDK 延迟到首次未命中时创建。"""
        self.config = config or load_config()
        self.provider = provider or self.config.llm.provider
        settings = self.config.llm.providers[self.provider]
        self.model = model or settings["model"]
        self.cache = cache if cache is not None else LLMDiskCache(self.config.llm.cache_path)
        self.pricing = TokenPricing(self.config.pricing)
        self.mock_handler = mock_handler
        self.scripted_responses = iter(scripted_responses) if scripted_responses is not None else None
        self._sdk = sdk_client

    def _sdk_options(self) -> dict:
        """从环境变量读取云端密钥；关闭 SDK 内置重试，统一由外层控制重试次数。"""
        settings = self.config.llm.providers[self.provider]
        key = os.getenv(settings.get("api_key_env", "DEEPSEEK_API_KEY")) if self.provider == "deepseek_api" else "local-unused"
        if not key:
            raise ValueError("Set the configured API key environment variable before cloud use")
        options = {"api_key": key, "base_url": settings["base_url"],
                   "timeout": self.config.llm.timeout_sec, "max_retries": 0}
        # 回环地址必须直连本机，不能让全局 HTTP_PROXY 把本地问题与证据发往代理。
        if self.provider == "local_vllm" and urlparse(settings["base_url"]).hostname in {"127.0.0.1", "localhost", "::1"}:
            options["http_client"] = DefaultHttpxClient(trust_env=False)
        return options

    def _request(self, messages: list[dict[str, Any]], *, tools: Any, tool_choice: Any,
                 temperature: float | None, max_tokens: int | None,
                 response_format: Any, seed: int | None) -> tuple[dict, str]:
        """合并默认生成参数并省略未指定的可选字段，生成与实际请求一致的缓存键。"""
        request = {"model": self.model, "messages": messages,
                   "temperature": self.config.llm.temperature if temperature is None else temperature,
                   "max_tokens": self.config.llm.max_tokens if max_tokens is None else max_tokens}
        for key, value in [("tools", tools), ("tool_choice", tool_choice), ("response_format", response_format), ("seed", seed)]:
            if value is not None:
                request[key] = value
        return request, self.cache.make_key(provider=self.provider, **request)

    def _cached(self, key: str) -> LLMResponse | None:
        """回放磁盘响应，保留原用量便于追踪，将本次新增费用置零。"""
        entry = self.cache.get(key)
        if entry is None:
            return None
        usage = LLMUsageRecord.model_validate(entry["usage"]).model_copy(update={"cached": True, "cost_rmb": 0.0})
        return self._response(entry["response"], usage)

    def _response(self, payload: dict, usage: LLMUsageRecord) -> LLMResponse:
        """从第一条候选消息提取正文和工具调用，保留原始响应供后续审计。"""
        message = payload["choices"][0]["message"]
        return LLMResponse(content=message.get("content") or "", tool_calls=message.get("tool_calls") or [],
                           model=payload.get("model", self.model), usage=usage,
                           cached=usage.cached, cost_rmb=usage.cost_rmb, payload=payload)

    def _mock(self, request: dict) -> str | dict:
        """按自定义处理函数、预设响应序列、默认回显的优先级生成离线响应。"""
        if self.mock_handler is not None:
            return self.mock_handler(**request)
        if self.scripted_responses is not None:
            return next(self.scripted_responses)
        return "mock: " + str(request["messages"][-1].get("content", ""))

    def _finish(self, raw: Any, key: str, request: dict) -> LLMResponse:
        """统一响应格式，用实际或估算 Token 计算费用，再将响应与用量写入缓存。"""
        if isinstance(raw, str):
            payload = {"model": self.model, "choices": [{"message": {"role": "assistant", "content": raw}}]}
        else:
            payload = raw if isinstance(raw, dict) else raw.model_dump(mode="json")
        tokens = payload.get("usage") or {}
        fields = {k: v for k, v in request.items() if k != "messages"}
        prompt = tokens.get("prompt_tokens", estimate_input_tokens(request["messages"], **fields))
        # 后端未返回用量时以输入字节估计、输出上限记账；此时 cost_rmb 是估算值。
        completion = tokens.get("completion_tokens", request["max_tokens"])
        # 兼容 DeepSeek 专有缓存字段与 OpenAI 风格的嵌套缓存字段。
        hits = tokens.get("prompt_cache_hit_tokens", (tokens.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        cost = self.pricing.estimate_cost(self.provider, self.model, prompt, completion, cache_hit_tokens=hits)
        usage = LLMUsageRecord(provider=self.provider, model=self.model, prompt_tokens=prompt,
                               completion_tokens=completion, prompt_cache_hit_tokens=hits,
                               prompt_cache_miss_tokens=prompt - hits, cost_rmb=cost,
                               timestamp=datetime.now(timezone.utc).isoformat(), request_id=uuid.uuid4().hex)
        response = self._response(payload, usage)
        # 只缓存完整成功响应；失败请求的费用未知，评测账单仍需按供应商实际结算核对。
        self.cache.put(key, payload, usage.model_dump(), self.model)
        return response

    def _retry_options(self) -> dict:
        """为临时错误配置有限次数的指数退避，耗尽后抛出原始异常。"""
        return {"retry": retry_if_exception(_transient), "stop": stop_after_attempt(self.config.llm.max_retries),
                "wait": wait_exponential(multiplier=0.5, min=0.5, max=8), "reraise": True}

    def chat(self, messages: list[dict[str, Any]], *, tools: Any = None, tool_choice: Any = None,
             temperature: float | None = None, max_tokens: int | None = None,
             response_format: Any = None, seed: int | None = None) -> LLMResponse:
        """先查缓存，再调用后端；成功后记录用量和费用，失败则按临时错误策略重试。"""
        request, key = self._request(messages, tools=tools, tool_choice=tool_choice, temperature=temperature,
                                     max_tokens=max_tokens, response_format=response_format, seed=seed)
        # 缓存命中直接回放，既不创建 SDK，也不产生新的远端费用。
        cached = self._cached(key)
        if cached is not None:
            return cached
        for attempt in Retrying(**self._retry_options()):
            with attempt:
                if self.provider != "mock" and self._sdk is None:
                    self._sdk = OpenAI(**self._sdk_options())
                raw = self._mock(request) if self.provider == "mock" else self._sdk.chat.completions.create(**request)
                return self._finish(raw, key, request)
        raise RuntimeError("Retry loop ended unexpectedly")

    async def achat(self, *args, **kwargs) -> LLMResponse:
        """把同步调用移入线程，复用相同缓存、计费与重试流程，避免阻塞事件循环。"""
        return await asyncio.to_thread(self.chat, *args, **kwargs)

    complete = chat
    acomplete = achat
