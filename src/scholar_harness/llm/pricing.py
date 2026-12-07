"""Configurable RMB/million-token tariffs for the requested V3/R1 policy.

Defaults are the non-promotional 2025-02-26 tariff, not a claim about live
2026 pricing. Review the YAML rate card before any paid benchmark.
"""

import json
import math
from decimal import Decimal
from typing import Any

DEFAULT_RATES = {
    "deepseek-chat": {
        "peak": {"input_cache_hit": 0.5, "input_cache_miss": 2.0, "output": 8.0},
        "off_peak": {"input_cache_hit": 0.25, "input_cache_miss": 1.0, "output": 4.0},
    },
    "deepseek-reasoner": {
        "peak": {"input_cache_hit": 1.0, "input_cache_miss": 4.0, "output": 16.0},
        "off_peak": {"input_cache_hit": 0.25, "input_cache_miss": 1.0, "output": 4.0},
    },
}


class TokenPricing:
    def __init__(self, rates: dict[str, Any] | None = None):
        self.rates = rates or DEFAULT_RATES
        for periods in self.rates.values():
            for period in ("peak", "off_peak"):
                for key in ("input_cache_hit", "input_cache_miss", "output"):
                    value = float(periods[period][key])
                    if not math.isfinite(value) or value < 0:
                        raise ValueError("Token prices must be finite and nonnegative")

    def estimate_cost(self, provider: str, model: str, prompt_tokens: int,
                      completion_tokens: int, *, off_peak: bool = False,
                      cache_hit_tokens: int = 0) -> float:
        if provider in {"mock", "local_vllm"}:
            return 0.0
        if provider != "deepseek_api":
            raise ValueError(f"Unsupported provider: {provider}")
        if model not in self.rates:
            raise ValueError(f"No configured price for model: {model}")
        if min(prompt_tokens, completion_tokens, cache_hit_tokens) < 0 or cache_hit_tokens > prompt_tokens:
            raise ValueError("Invalid token usage")
        rates = self.rates[model]["off_peak" if off_peak else "peak"]
        return float((Decimal(cache_hit_tokens) * Decimal(str(rates["input_cache_hit"]))
                      + Decimal(prompt_tokens - cache_hit_tokens) * Decimal(str(rates["input_cache_miss"]))
                      + Decimal(completion_tokens) * Decimal(str(rates["output"]))) / Decimal(1_000_000))


def estimate_input_tokens(messages: list[dict[str, Any]], **request_fields: Any) -> int:
    """Conservative UTF-8 byte bound, including tool schemas and chat framing.

    Reuse tiktoken if already loaded; never download its vocabulary during an
    offline run. Byte fallback also bounds multilingual/JSON-heavy inputs.
    """
    serialized = json.dumps({"messages": messages, **request_fields}, ensure_ascii=False, sort_keys=True)
    byte_bound = len(serialized.encode("utf-8"))
    try:
        from tiktoken.registry import ENCODINGS
        encoding = ENCODINGS.get("cl100k_base")
        if encoding is not None:
            byte_bound = max(byte_bound, len(encoding.encode(serialized, disallowed_special=())))
    except ImportError:
        pass
    return byte_bound + 64 * len(messages) + 1024
