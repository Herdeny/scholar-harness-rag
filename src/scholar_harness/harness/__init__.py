"""动态 Harness 公共入口；轨迹模块可直接用 python -m 独立查看。"""

__all__ = ["DynamicHarnessRunner", "AgentState", "VerifiedFact", "LoopBreaker",
           "ReadOnlySubagentRunner", "StepTrace", "TurnTrace", "TraceLogger",
           "ComplexityRouter", "RouteDecision", "FastPathResult"]


def __getattr__(name):
    """按需导出，避免执行 trace CLI 时提前导入同名模块产生 runpy 警告。"""
    from importlib import import_module
    modules = {"DynamicHarnessRunner": "loop", "AgentState": "state", "VerifiedFact": "state",
               "LoopBreaker": "hooks", "ReadOnlySubagentRunner": "subagent",
               "StepTrace": "trace", "TurnTrace": "trace", "TraceLogger": "trace",
               "ComplexityRouter": "router", "RouteDecision": "router", "FastPathResult": "router"}
    if name not in modules:
        raise AttributeError(name)
    return getattr(import_module(f"{__name__}.{modules[name]}"), name)
