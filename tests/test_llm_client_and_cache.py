"""离线验证统一客户端、用量计费、磁盘缓存以及重试；禁止真实网络请求。"""

import asyncio
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import pytest
from openai import APIConnectionError, BadRequestError, RateLimitError

from scholar_harness.config import ScholarConfig, load_config
from scholar_harness.contracts import DocumentChunk, EvalQuestion
from scholar_harness.llm import LLMDiskCache, UnifiedLLMClient
from scholar_harness.llm.pricing import TokenPricing, estimate_input_tokens

MESSAGES = [{"role": "user", "content": "What is retrieval?"}]


@pytest.fixture(autouse=True)
def prohibit_network(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("Unit tests must never access the network")
    monkeypatch.setattr(httpx.Client, "send", fail)
    monkeypatch.setattr(httpx.AsyncClient, "send", fail)


def payload(text="answer", prompt=100, completion=20, hits=40):
    return {"model": "deepseek-chat", "choices": [{"message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "prompt_cache_hit_tokens": hits}}


class FakeSDK:
    def __init__(self, outcomes=None):
        self.calls = 0
        self.outcomes = iter(outcomes or [payload()])
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.calls += 1
        result = next(self.outcomes)
        if isinstance(result, Exception):
            raise result
        return result


def make_client(tmp_path, provider="deepseek_api", sdk=None, **kwargs):
    return UnifiedLLMClient(provider, cache=LLMDiskCache(tmp_path / "cache.sqlite3"),
                            sdk_client=sdk, **kwargs)


def test_cache_hit_bypasses_network_and_keeps_original_usage(tmp_path):
    sdk = FakeSDK()
    client = make_client(tmp_path, sdk=sdk)
    first = client.chat(MESSAGES, max_tokens=100)
    second = client.chat(MESSAGES, max_tokens=100)
    assert first.content == second.content == "answer"
    assert not first.cached
    assert first.cost_rmb == pytest.approx((40 * 0.5 + 60 * 2 + 20 * 8) / 1_000_000)
    assert first.usage.prompt_cache_hit_tokens == 40
    assert first.usage.prompt_cache_miss_tokens == 60
    assert first.usage.timestamp and first.usage.request_id
    assert second.cached and second.usage.cached
    assert second.cost_rmb == second.usage.cost_rmb == 0
    assert second.usage.request_id == first.usage.request_id
    assert sdk.calls == 1
    replay = make_client(tmp_path)
    assert replay.chat(MESSAGES, max_tokens=100).cached


@pytest.mark.parametrize("provider", ["local_vllm", "mock"])
def test_free_providers_record_tokens_and_zero_cost(tmp_path, provider):
    client = make_client(tmp_path, provider, sdk=FakeSDK())
    response = client.chat(MESSAGES)
    assert response.cost_rmb == response.usage.cost_rmb == 0
    assert response.usage.prompt_tokens > 0 and response.usage.completion_tokens > 0
    assert response.usage.provider == provider


def test_cloud_cost_is_recorded_without_amount_or_time_gate(tmp_path):
    sdk = FakeSDK([payload(prompt=1_000_000, completion=40_000_000, hits=0)])
    response = make_client(tmp_path, sdk=sdk).chat(MESSAGES, max_tokens=40_000_000)
    # 使用离线 SDK 返回大用量，验证费用只用于展示，不存在原来的金额熔断。
    assert response.cost_rmb == response.usage.cost_rmb == 322
    assert sdk.calls == 1


def test_client_uses_configured_rates_and_openai_cached_token_field(tmp_path):
    config = ScholarConfig(pricing={"deepseek-chat": {
        "input_cache_hit": 1, "input_cache_miss": 3, "output": 5}})
    raw = payload()
    raw["usage"].pop("prompt_cache_hit_tokens")
    raw["usage"]["prompt_tokens_details"] = {"cached_tokens": 40}
    response = make_client(tmp_path, config=config, sdk=FakeSDK([raw])).chat(MESSAGES)
    assert response.cost_rmb == pytest.approx((40 + 60 * 3 + 20 * 5) / 1_000_000)
    assert response.usage.prompt_cache_hit_tokens == 40
    assert response.usage.prompt_cache_miss_tokens == 60


def test_missing_cloud_credentials_fail_without_network(tmp_path, monkeypatch):
    monkeypatch.setattr("scholar_harness.config.load_dotenv_file", lambda *a, **k: None)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(ValueError, match="API key environment"):
        make_client(tmp_path).chat(MESSAGES)


def test_mock_custom_and_scripted_tool_responses(tmp_path):
    client = make_client(tmp_path, "mock", scripted_responses=["first", "second"])
    assert client.chat(MESSAGES).content == "first"
    assert client.chat(MESSAGES, seed=42).content == "second"
    handler = make_client(tmp_path / "handler", "mock", mock_handler=lambda **req: str(req["messages"][0]["content"]))
    assert handler.chat(MESSAGES).content == MESSAGES[0]["content"]
    tool = {"id": "call_1", "type": "function", "function": {"name": "query_sql", "arguments": '{"sql":"SELECT 1"}'}}
    scripted = make_client(tmp_path / "tool", "mock", scripted_responses=[{
        "choices": [{"message": {"content": None, "tool_calls": [tool]}}],
    }])
    assert scripted.chat(MESSAGES).tool_calls == [tool]


def test_cache_key_normalized_and_all_generation_fields_included():
    base = {"provider": "mock", "model": "mock", "messages": MESSAGES}
    key = LLMDiskCache.make_key(**base)
    assert key == LLMDiskCache.make_key(**{**base, "messages": [{"content": "What is retrieval?", "role": "user"}]})
    for field, value in {"provider": "local_vllm", "model": "other", "messages": [], "tools": [],
                         "tool_choice": "auto", "temperature": 0.1, "max_tokens": 1,
                         "response_format": {"type": "json_object"}, "seed": 1}.items():
        assert LLMDiskCache.make_key(**{**base, field: value}) != key


def _cache_in_process(args):
    path, number = args
    cache = LLMDiskCache(path)
    cache.put(str(number), {"number": number}, {"tokens": 1}, "mock")
    return cache.get(str(number))["response"]["number"]


def test_cache_wal_thread_and_process_safety(tmp_path):
    path = str(tmp_path / "cache.sqlite3")
    with ProcessPoolExecutor(max_workers=3) as pool:
        assert list(pool.map(_cache_in_process, [(path, n) for n in range(12)])) == list(range(12))
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(_cache_in_process, [(path, n) for n in range(12)])) == list(range(12))


def test_pricing_cache_tokens_and_custom_rates():
    pricing = TokenPricing()
    assert pricing.estimate_cost("deepseek_api", "deepseek-chat", 1_000_000, 1_000_000) == 10
    assert pricing.estimate_cost("deepseek_api", "deepseek-chat", 1_000_000, 1_000_000, cache_hit_tokens=1_000_000) == 8.5
    assert pricing.estimate_cost("deepseek_api", "deepseek-reasoner", 1_000_000, 1_000_000) == 20
    custom = TokenPricing({"custom": {"input_cache_hit": 1, "input_cache_miss": 10, "output": 20}})
    assert custom.estimate_cost("deepseek_api", "custom", 1_000_000, 0) == 10
    with pytest.raises(ValueError, match="No configured price"):
        pricing.estimate_cost("deepseek_api", "unpriced", 1, 1)
    assert estimate_input_tokens([{"role": "user", "content": "你好"}]) >= len("你好".encode())
    assert estimate_input_tokens(MESSAGES, tools=[{"description": "x" * 1000}]) > estimate_input_tokens(MESSAGES)


def test_transient_retry_then_records_success(tmp_path, monkeypatch):
    import scholar_harness.llm.client as client_module
    from tenacity import wait_none
    monkeypatch.setattr(client_module, "wait_exponential", lambda **kwargs: wait_none())
    sdk = FakeSDK([APIConnectionError(request=httpx.Request("POST", "http://offline.invalid")), payload()])
    client = make_client(tmp_path, sdk=sdk)
    response = client.chat(MESSAGES)
    assert response.content == "answer"
    assert sdk.calls == 2
    assert response.cost_rmb > 0
    assert client.chat(MESSAGES).cached
    assert sdk.calls == 2


def test_rate_limit_retry_and_permanent_error_no_retry(tmp_path, monkeypatch):
    import scholar_harness.llm.client as client_module
    from tenacity import wait_none
    monkeypatch.setattr(client_module, "wait_exponential", lambda **kwargs: wait_none())
    request = httpx.Request("POST", "http://offline.invalid")
    rate_limit = RateLimitError("rate limited", response=httpx.Response(429, request=request), body=None)
    sdk = FakeSDK([rate_limit, payload()])
    assert make_client(tmp_path, sdk=sdk).chat(MESSAGES).content == "answer"
    assert sdk.calls == 2
    bad_request = BadRequestError("invalid input", response=httpx.Response(400, request=request), body=None)
    sdk = FakeSDK([bad_request, payload()])
    with pytest.raises(BadRequestError):
        make_client(tmp_path / "bad", sdk=sdk).chat(MESSAGES)
    assert sdk.calls == 1


def test_missing_usage_uses_conservative_estimate(tmp_path):
    sdk = FakeSDK([{"choices": [{"message": {"content": "answer"}}]}])
    client = make_client(tmp_path, sdk=sdk)
    response = client.chat(MESSAGES, max_tokens=100, response_format={"type": "json_object"})
    assert response.usage.completion_tokens == 100
    assert response.usage.prompt_tokens >= estimate_input_tokens(MESSAGES)
    assert response.cost_rmb == client.pricing.estimate_cost(
        "deepseek_api", "deepseek-chat", response.usage.prompt_tokens, 100)


def test_async_chat_mock_and_cache(tmp_path):
    calls = []
    caller_thread = threading.get_ident()
    def create(**request):
        assert threading.get_ident() != caller_thread
        calls.append(request)
        return payload()
    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    client = make_client(tmp_path, sdk=sdk)
    async def run():
        first = await client.achat(MESSAGES, max_tokens=100)
        replay = await client.achat(MESSAGES, max_tokens=100)
        assert first.content == replay.content == "answer" and replay.cached
        mock = make_client(tmp_path / "mock", "mock", mock_handler=create)
        assert (await mock.achat(MESSAGES)).cost_rmb == 0
    asyncio.run(run())
    assert len(calls) == 2
    assert calls[0]["max_tokens"] == 100


def test_config_environment_and_independent_contract_defaults(monkeypatch):
    monkeypatch.setenv("LOCAL_VLLM_MODEL", "local-test")
    config = load_config("configs/default.yaml")
    assert config.llm.providers["local_vllm"]["model"] == "local-test"
    assert config.retrieval.top_k == 5
    first = DocumentChunk(chunk_id="c", paper_id="p", text="text")
    second = DocumentChunk(chunk_id="d", paper_id="p", text="text")
    first.metadata["test"] = True
    assert second.metadata == {}
    first_config = ScholarConfig()
    second_config = ScholarConfig()
    first_config.llm.providers["mock"]["model"] = "changed"
    assert second_config.llm.providers["mock"]["model"] == "mock"
    question = EvalQuestion(qid="q", dataset="test", split="dev", question="?", gold_answers=[])
    assert question.gold_doc_ids == []
