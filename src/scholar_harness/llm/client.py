"""One cached, guarded interface for local, cloud and offline chat models."""

import asyncio
import inspect
import os
from collections.abc import Callable, Iterable
from typing import Any

from openai import APIConnectionError, APIStatusError, AsyncOpenAI, OpenAI
from pydantic import BaseModel, Field
from tenacity import AsyncRetrying, Retrying, retry_if_exception, stop_after_attempt, wait_exponential

from scholar_harness.config import ScholarConfig, load_config
from scholar_harness.contracts import LLMUsageRecord
from scholar_harness.llm.cache import LLMDiskCache
from scholar_harness.llm.guard import CostOffPeakGuard
from scholar_harness.llm.pricing import TokenPricing, estimate_input_tokens


class LLMResponse(BaseModel):
    content: str = ""
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    model: str = ""
    usage: LLMUsageRecord
    cached: bool = False
    cost_rmb: float = 0.0
    payload: dict[str, Any] = Field(default_factory=dict)


def _transient(exc: BaseException) -> bool:
    return isinstance(exc, APIConnectionError) or (
        isinstance(exc, APIStatusError) and (exc.status_code in {408, 409, 429} or exc.status_code >= 500)
    )


class UnifiedLLMClient:
    def __init__(self, provider: str | None = None, model: str | None = None, *,
                 config: ScholarConfig | None = None, cache: LLMDiskCache | None = None,
                 guard: CostOffPeakGuard | None = None,
                 mock_handler: Callable[..., Any] | None = None,
                 scripted_responses: Iterable[str | dict] | None = None,
                 sdk_client: Any = None, async_sdk_client: Any = None):
        self.config = config or load_config()
        self.provider = provider or self.config.llm.provider
        if self.provider not in {"local_vllm", "deepseek_api", "mock"}:
            raise ValueError(f"Unsupported provider: {self.provider}")
        settings = self.config.llm.providers[self.provider]
        self.model = model or settings["model"]
        self.cache = cache if cache is not None else LLMDiskCache(self.config.llm.cache_path)
        self.guard = guard if guard is not None else CostOffPeakGuard(
            budget=self.config.budget, off_peak=self.config.off_peak,
            ledger_path=self.config.llm.ledger_path, pricing=TokenPricing(self.config.pricing),
        )
        self.mock_handler = mock_handler
        self.scripted_responses = iter(scripted_responses) if scripted_responses is not None else None
        self._sdk = sdk_client
        self._async_sdk = async_sdk_client

    def _sdk_options(self) -> dict:
        settings = self.config.llm.providers[self.provider]
        key = os.getenv(settings.get("api_key_env", "DEEPSEEK_API_KEY")) if self.provider == "deepseek_api" else "local-unused"
        if not key:
            raise ValueError("Set the configured API key environment variable before cloud use")
        return {"api_key": key, "base_url": settings["base_url"],
                "timeout": self.config.llm.timeout_sec, "max_retries": 0}

    def _request(self, messages: list[dict[str, Any]], *, tools: Any, tool_choice: Any,
                 temperature: float | None, max_tokens: int | None,
                 response_format: Any, seed: int | None) -> tuple[dict, str]:
        request = {"model": self.model, "messages": messages,
                   "temperature": self.config.llm.temperature if temperature is None else temperature,
                   "max_tokens": self.config.llm.max_tokens if max_tokens is None else max_tokens}
        if request["max_tokens"] <= 0:
            raise ValueError("max_tokens must be positive")
        for key, value in [("tools", tools), ("tool_choice", tool_choice), ("response_format", response_format), ("seed", seed)]:
            if value is not None:
                request[key] = value
        return request, self.cache.make_key(provider=self.provider, **request)

    def _cached(self, key: str) -> LLMResponse | None:
        entry = self.cache.get(key)
        if entry is None:
            return None
        usage = LLMUsageRecord.model_validate(entry["usage"]).model_copy(update={"cached": True, "cost_rmb": 0.0})
        return self._response(entry["response"], usage)

    def _response(self, payload: dict, usage: LLMUsageRecord) -> LLMResponse:
        message = payload["choices"][0]["message"]
        return LLMResponse(content=message.get("content") or "", tool_calls=message.get("tool_calls") or [],
                           model=payload.get("model", self.model), usage=usage,
                           cached=usage.cached, cost_rmb=usage.cost_rmb, payload=payload)

    def _reserve(self, request: dict, allow_peak: bool, is_batch: bool, allow_peak_batch: bool):
        fields = {k: v for k, v in request.items() if k != "messages"}
        return self.guard.reserve(self.provider, self.model, estimate_input_tokens(request["messages"], **fields),
                                  request["max_tokens"], allow_peak=allow_peak, is_batch=is_batch,
                                  allow_peak_batch=allow_peak_batch)

    def _mock(self, request: dict) -> str | dict:
        if self.mock_handler is not None:
            return self.mock_handler(**request)
        if self.scripted_responses is not None:
            return next(self.scripted_responses)
        return "mock: " + str(request["messages"][-1].get("content", ""))

    def _finish(self, raw: Any, reservation, key: str, request: dict) -> LLMResponse:
        if isinstance(raw, str):
            payload = {"model": self.model, "choices": [{"message": {"role": "assistant", "content": raw}}]}
        else:
            payload = raw if isinstance(raw, dict) else raw.model_dump(mode="json")
        tokens = payload.get("usage") or {}
        fields = {k: v for k, v in request.items() if k != "messages"}
        prompt = tokens.get("prompt_tokens", estimate_input_tokens(request["messages"], **fields))
        # Missing usage is charged at the full output allowance, never guessed down.
        completion = tokens.get("completion_tokens", request["max_tokens"])
        hits = tokens.get("prompt_cache_hit_tokens", (tokens.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        usage = self.guard.record_usage(reservation, prompt_tokens=prompt, completion_tokens=completion, cache_hit_tokens=hits)
        response = self._response(payload, usage)
        self.cache.put(key, payload, usage.model_dump(), self.model)
        return response

    def _retry_options(self) -> dict:
        return {"retry": retry_if_exception(_transient), "stop": stop_after_attempt(self.config.llm.max_retries),
                "wait": wait_exponential(multiplier=0.5, min=0.5, max=8), "reraise": True}

    def chat(self, messages: list[dict[str, Any]], *, tools: Any = None, tool_choice: Any = None,
             temperature: float | None = None, max_tokens: int | None = None,
             response_format: Any = None, seed: int | None = None, allow_peak: bool = False,
             is_batch: bool = False, allow_peak_batch: bool = False) -> LLMResponse:
        request, key = self._request(messages, tools=tools, tool_choice=tool_choice, temperature=temperature,
                                     max_tokens=max_tokens, response_format=response_format, seed=seed)
        cached = self._cached(key)
        if cached is not None:
            return cached
        for attempt in Retrying(**self._retry_options()):
            with attempt:
                reservation = self._reserve(request, allow_peak, is_batch, allow_peak_batch)
                if self.provider != "mock" and self._sdk is None:
                    self._sdk = OpenAI(**self._sdk_options())
                raw = self._mock(request) if self.provider == "mock" else self._sdk.chat.completions.create(**request)
                return self._finish(raw, reservation, key, request)
        raise RuntimeError("Retry loop ended unexpectedly")

    async def achat(self, messages: list[dict[str, Any]], *, tools: Any = None, tool_choice: Any = None,
                    temperature: float | None = None, max_tokens: int | None = None,
                    response_format: Any = None, seed: int | None = None, allow_peak: bool = False,
                    is_batch: bool = False, allow_peak_batch: bool = False) -> LLMResponse:
        request, key = self._request(messages, tools=tools, tool_choice=tool_choice, temperature=temperature,
                                     max_tokens=max_tokens, response_format=response_format, seed=seed)
        cached = await asyncio.to_thread(self._cached, key)
        if cached is not None:
            return cached
        async for attempt in AsyncRetrying(**self._retry_options()):
            with attempt:
                reservation = await asyncio.to_thread(self._reserve, request, allow_peak, is_batch, allow_peak_batch)
                if self.provider != "mock" and self._async_sdk is None:
                    self._async_sdk = AsyncOpenAI(**self._sdk_options())
                if self.provider == "mock":
                    raw = self._mock(request)
                    if inspect.isawaitable(raw):
                        raw = await raw
                else:
                    raw = await self._async_sdk.chat.completions.create(**request)
                return await asyncio.to_thread(self._finish, raw, reservation, key, request)
        raise RuntimeError("Retry loop ended unexpectedly")

    complete = chat
    acomplete = achat
