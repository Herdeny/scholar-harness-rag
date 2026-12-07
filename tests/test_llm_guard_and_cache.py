"""Offline policy, accounting and provider integration checks."""

import asyncio
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import httpx
import pytest
from openai import APIConnectionError, BadRequestError, RateLimitError
from pydantic import ValidationError

from scholar_harness.config import BudgetConfig, load_config
from scholar_harness.contracts import DocumentChunk, EvalQuestion
from scholar_harness.llm import BudgetExceededError, CostOffPeakGuard, LLMDiskCache, OffPeakWindowError, UnifiedLLMClient
from scholar_harness.llm.pricing import TokenPricing, estimate_input_tokens

CST = ZoneInfo("Asia/Shanghai")
MESSAGES = [{"role": "user", "content": "What is retrieval?"}]


def clock(hour=2, minute=0):
    return datetime(2026, 12, 8, hour, minute, tzinfo=CST)


@pytest.fixture(autouse=True)
def prohibit_network(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("Unit tests must never access the network")
    monkeypatch.setattr(httpx.Client, "send", fail)
    monkeypatch.setattr(httpx.AsyncClient, "send", fail)


def make_guard(tmp_path, hour=2, **kwargs):
    return CostOffPeakGuard(ledger_path=tmp_path / "ledger.jsonl", now_fn=lambda: clock(hour), **kwargs)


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


def make_client(tmp_path, provider="deepseek_api", hour=2, sdk=None, **kwargs):
    return UnifiedLLMClient(provider, cache=LLMDiskCache(tmp_path / "cache.sqlite3"),
                            guard=make_guard(tmp_path, hour), sdk_client=sdk, **kwargs)


@pytest.mark.parametrize("hour,minute,expected", [(0,29,False),(0,30,True),(2,0,True),(8,29,True),(8,30,False),(14,0,False)])
def test_off_peak_boundaries(tmp_path, hour, minute, expected):
    guard = make_guard(tmp_path)
    assert guard.is_off_peak(clock(hour, minute)) is expected
    assert guard.is_off_peak(clock(hour, minute).astimezone(timezone.utc)) is expected
    assert guard.is_off_peak(clock(hour, minute).replace(tzinfo=None)) is expected


def test_cross_midnight_policy(tmp_path):
    guard = make_guard(tmp_path, off_peak={"start_hhmm": "22:00", "end_hhmm": "06:00"})
    assert guard.is_off_peak(clock(23))
    assert guard.is_off_peak(clock(2))
    assert not guard.is_off_peak(clock(6))
    assert not guard.is_off_peak(clock(14))


def test_peak_block_and_explicit_batch_override(tmp_path):
    guard = make_guard(tmp_path, 14)
    with pytest.raises(OffPeakWindowError):
        guard.reserve("deepseek_api", "deepseek-chat", 100, 100)
    with pytest.raises(OffPeakWindowError):
        guard.reserve("deepseek_api", "deepseek-chat", 100, 100, allow_peak=True, is_batch=True)
    guard.reserve("deepseek_api", "deepseek-chat", 100, 100, allow_peak=True, is_batch=True, allow_peak_batch=True)


def test_peak_blocks_before_cloud_sdk_or_credentials(tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    client = make_client(tmp_path, hour=14)
    with pytest.raises(OffPeakWindowError):
        client.chat(MESSAGES)
    with pytest.raises(OffPeakWindowError):
        asyncio.run(client.achat(MESSAGES))


def test_peak_smoke_request_cap(tmp_path):
    guard = make_guard(tmp_path, 14)
    for _ in range(5):
        reservation = guard.reserve("deepseek_api", "deepseek-chat", 100, 10, allow_peak=True)
        guard.record_usage(reservation, prompt_tokens=100, completion_tokens=10)
    with pytest.raises(BudgetExceededError, match="Peak smoke"):
        guard.reserve("deepseek_api", "deepseek-chat", 100, 10, allow_peak=True)
    assert guard.snapshot().peak_requests == 5


def test_peak_smoke_spend_cap(tmp_path):
    guard = make_guard(tmp_path, 14, budget={"peak_smoke_budget_rmb": 0.001})
    with pytest.raises(BudgetExceededError, match="Peak smoke"):
        guard.reserve("deepseek_api", "deepseek-chat", 100, 1000, allow_peak=True)


def test_per_run_budget_reserves_before_dispatch(tmp_path):
    guard = make_guard(tmp_path, budget={"per_run_budget_rmb": 0.01})
    guard.reserve("deepseek_api", "deepseek-chat", 0, 1000)
    with pytest.raises(BudgetExceededError, match="Per-run"):
        guard.reserve("deepseek_api", "deepseek-chat", 0, 1000)
    assert guard.snapshot().reserved_rmb == 0.008


def test_persistent_project_budget_across_runs(tmp_path):
    settings = {"total_project_budget_rmb": 0.01, "per_run_budget_rmb": 1}
    guard = make_guard(tmp_path, budget=settings)
    reservation = guard.reserve("deepseek_api", "deepseek-chat", 0, 1000)
    guard.record_usage(reservation, prompt_tokens=0, completion_tokens=1000)
    next_run = make_guard(tmp_path, budget=settings)
    assert next_run.snapshot().cumulative_rmb == 0.004
    assert next_run.snapshot().run_rmb == 0
    with pytest.raises(BudgetExceededError, match="Cumulative"):
        next_run.reserve("deepseek_api", "deepseek-chat", 0, 1000)


def test_hard_300_cap_and_invalid_budget(tmp_path):
    with pytest.raises(ValidationError):
        BudgetConfig(total_project_budget_rmb=301)
    with pytest.raises(ValidationError):
        BudgetConfig(total_project_budget_rmb=float("nan"))
    guard = make_guard(tmp_path, budget={"per_run_budget_rmb": 300})
    guard.reserve("deepseek_api", "deepseek-chat", 0, 37_000_000)
    with pytest.raises(BudgetExceededError):
        make_guard(tmp_path, budget={"per_run_budget_rmb": 300}).reserve("deepseek_api", "deepseek-chat", 0, 500_000)


def test_299_rmb_actual_spend_persists_and_300_is_blocked(tmp_path):
    guard = make_guard(tmp_path, 14, budget={"per_run_budget_rmb": 300, "peak_smoke_budget_rmb": 300})
    reservation = guard.reserve("deepseek_api", "deepseek-chat", 0, 37_375_000, allow_peak=True)
    guard.record_usage(reservation, prompt_tokens=0, completion_tokens=37_375_000)
    next_run = make_guard(tmp_path)
    assert next_run.snapshot().cumulative_rmb == 299
    with pytest.raises(BudgetExceededError, match="Cumulative"):
        next_run.reserve("deepseek_api", "deepseek-chat", 0, 125_000)


def test_failed_requests_keep_reservation_and_corrupt_ledger_fails_closed(tmp_path):
    guard = make_guard(tmp_path)
    guard.reserve("deepseek_api", "deepseek-chat", 100, 100)
    assert make_guard(tmp_path).snapshot().reserved_rmb > 0
    guard.ledger_path.write_text("not json\n")
    with pytest.raises(BudgetExceededError, match="corrupt"):
        guard.reserve("deepseek_api", "deepseek-chat", 1, 1)


def test_duplicate_settlement_rejected(tmp_path):
    guard = make_guard(tmp_path)
    reservation = guard.reserve("deepseek_api", "deepseek-chat", 100, 10)
    guard.record_usage(reservation, prompt_tokens=100, completion_tokens=10)
    with pytest.raises(ValueError, match="already settled"):
        guard.record_usage(reservation, prompt_tokens=100, completion_tokens=10)


def _reserve_in_process(ledger):
    guard = CostOffPeakGuard(ledger_path=ledger, now_fn=lambda: clock(),
                             budget={"total_project_budget_rmb": 0.01, "per_run_budget_rmb": 1})
    try:
        guard.reserve("deepseek_api", "deepseek-chat", 0, 1000)
        return True
    except BudgetExceededError:
        return False


def test_project_reservation_atomic_across_processes(tmp_path):
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_reserve_in_process, [str(tmp_path / "ledger.jsonl")] * 8))
    assert sum(results) == 1


def test_cache_hit_bypasses_network_and_peak_guard(tmp_path):
    sdk = FakeSDK()
    client = make_client(tmp_path, sdk=sdk)
    first = client.chat(MESSAGES, max_tokens=100)
    spend = client.guard.snapshot().cumulative_rmb
    client.guard.now_fn = lambda: clock(14)
    second = client.chat(MESSAGES, max_tokens=100)
    assert first.content == second.content == "answer"
    assert not first.cached and first.cost_rmb > 0
    assert second.cached and second.usage.cached
    assert second.cost_rmb == second.usage.cost_rmb == 0
    assert client.guard.snapshot().cumulative_rmb == spend
    assert sdk.calls == 1
    replay = make_client(tmp_path, hour=14)
    assert replay.chat(MESSAGES, max_tokens=100).cached
    with pytest.raises(OffPeakWindowError):
        client.chat([{"role": "user", "content": "new request"}], max_tokens=100)


@pytest.mark.parametrize("provider", ["local_vllm", "mock"])
def test_free_providers_skip_peak_and_log_zero(tmp_path, provider):
    client = make_client(tmp_path, provider, hour=14, sdk=FakeSDK())
    response = client.chat(MESSAGES)
    assert response.cost_rmb == 0
    assert client.guard.snapshot().cumulative_rmb == 0
    records = [json.loads(line) for line in client.guard.ledger_path.read_text().splitlines()]
    assert records[-1]["kind"] == "usage" and records[-1]["cost_rmb"] == 0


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


def test_pricing_cache_tokens_and_discount():
    pricing = TokenPricing()
    assert pricing.estimate_cost("deepseek_api", "deepseek-chat", 1_000_000, 1_000_000) == 10
    assert pricing.estimate_cost("deepseek_api", "deepseek-chat", 1_000_000, 1_000_000, off_peak=True, cache_hit_tokens=1_000_000) == 4.25
    assert pricing.estimate_cost("deepseek_api", "deepseek-reasoner", 1_000_000, 1_000_000) == 20
    assert pricing.estimate_cost("deepseek_api", "deepseek-reasoner", 1_000_000, 1_000_000, off_peak=True) == 5
    custom = TokenPricing({"custom": {"peak": {"input_cache_hit": 1, "input_cache_miss": 10, "output": 20},
                                       "off_peak": {"input_cache_hit": 0.5, "input_cache_miss": 5, "output": 10}}})
    assert custom.estimate_cost("deepseek_api", "custom", 1_000_000, 0) == 10
    with pytest.raises(ValueError, match="No configured price"):
        pricing.estimate_cost("deepseek_api", "unpriced", 1, 1)
    assert estimate_input_tokens([{"role": "user", "content": "你好"}]) >= len("你好".encode())
    assert estimate_input_tokens(MESSAGES, tools=[{"description": "x" * 1000}]) > estimate_input_tokens(MESSAGES)


def test_transient_retry_reserves_each_attempt(tmp_path, monkeypatch):
    import scholar_harness.llm.client as client_module
    from tenacity import wait_none
    monkeypatch.setattr(client_module, "wait_exponential", lambda **kwargs: wait_none())
    sdk = FakeSDK([APIConnectionError(request=httpx.Request("POST", "http://offline.invalid")), payload()])
    client = make_client(tmp_path, sdk=sdk)
    assert client.chat(MESSAGES).content == "answer"
    assert sdk.calls == 2
    assert client.guard.snapshot().reserved_rmb > 0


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


def test_missing_usage_charged_at_reserved_bound(tmp_path):
    sdk = FakeSDK([{"choices": [{"message": {"content": "answer"}}]}])
    client = make_client(tmp_path, sdk=sdk)
    response = client.chat(MESSAGES, max_tokens=100, response_format={"type": "json_object"})
    assert response.usage.completion_tokens == 100
    assert response.usage.prompt_tokens >= estimate_input_tokens(MESSAGES)
    assert client.guard.snapshot().reserved_rmb == 0


def test_async_sdk_mock_and_cache(tmp_path):
    calls = []
    async def create(**request):
        calls.append(request)
        return payload()
    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    client = make_client(tmp_path, async_sdk_client=sdk)
    async def run():
        first = await client.achat(MESSAGES)
        client.guard.now_fn = lambda: clock(14)
        replay = await client.achat(MESSAGES)
        assert first.content == replay.content == "answer" and replay.cached
        mock = make_client(tmp_path / "mock", "mock", mock_handler=create)
        assert (await mock.achat(MESSAGES)).cost_rmb == 0
    asyncio.run(run())
    assert len(calls) == 2


def test_config_environment_and_independent_contract_defaults(monkeypatch):
    monkeypatch.setenv("SCHOLAR_TOTAL_BUDGET_RMB", "250")
    monkeypatch.setenv("LOCAL_VLLM_MODEL", "local-test")
    config = load_config("configs/default.yaml")
    assert config.budget.total_project_budget_rmb == 250
    assert config.llm.providers["local_vllm"]["model"] == "local-test"
    assert config.retrieval.top_k == 5
    first = DocumentChunk(chunk_id="c", paper_id="p", text="text")
    second = DocumentChunk(chunk_id="d", paper_id="p", text="text")
    first.metadata["test"] = True
    assert second.metadata == {}
    question = EvalQuestion(qid="q", dataset="test", split="dev", question="?", gold_answers=[])
    assert question.gold_doc_ids == []
