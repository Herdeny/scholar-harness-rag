"""按配置费率估算调用费用，单位为元/百万 Token。

默认值是 2025-02-26 的历史非促销费率；每次付费评测前由统筹者核对
YAML 费率并汇报预估费用。本模块只计算费用，不拦截调用。"""

import json
from typing import Any

DEFAULT_RATES = {
    "deepseek-chat": {
        "input_cache_hit": 0.5, "input_cache_miss": 2.0, "output": 8.0,
    },
    "deepseek-reasoner": {
        "input_cache_hit": 1.0, "input_cache_miss": 4.0, "output": 16.0,
    },
}


class TokenPricing:
    """按模型查找三类 Token 单价，既可计算单次费用，也可供批量预估求和。"""
    def __init__(self, rates: dict[str, Any] | None = None):
        """优先使用传入费率；未提供时使用模块内的历史默认费率。"""
        self.rates = rates or DEFAULT_RATES

    def estimate_cost(self, provider: str, model: str, prompt_tokens: int,
                      completion_tokens: int, *, cache_hit_tokens: int = 0) -> float:
        """分别累计云端缓存命中输入、未命中输入和输出费用；本地与 mock 为零。"""
        if provider in {"mock", "local_vllm"}:
            return 0.0
        if provider != "deepseek_api":
            raise ValueError(f"Unsupported provider: {provider}")
        if model not in self.rates:
            raise ValueError(f"No configured price for model: {model}")
        rates = self.rates[model]
        # 输入总量已含缓存命中量，因此未命中量需先扣除；最后换算百万 Token 单位。
        return ((cache_hit_tokens * rates["input_cache_hit"])
                + ((prompt_tokens - cache_hit_tokens) * rates["input_cache_miss"])
                + (completion_tokens * rates["output"])) / 1_000_000


def estimate_input_tokens(messages: list[dict[str, Any]], **request_fields: Any) -> int:
    """按完整请求的 UTF-8 字节数保守估算输入 Token，包含工具结构与消息开销。

    仅复用已加载的 tiktoken 编码器，不在离线运行时下载词表；额外预留聊天封装开销。"""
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
