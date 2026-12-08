"""零云费用验证：环境文件、Qwen 工具协议、串行生成和开发试跑的确定性切片。"""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from fastapi.testclient import TestClient

from eval.real_pilot_support import SLICES, select_pilot_questions, write_report
from eval.run_real_pilot import main as run_pilot
from scholar_harness.config import load_config, load_dotenv_file
from scholar_harness.contracts import EvalQuestion
from scripts.serve_local_llm import MODEL, cache_is_complete, create_app, parse_tool_calls, resolve_model_path


def test_dotenv_loads_quotes_comments_and_preserves_exports(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCAL_VLLM_MODEL", "already-exported")
    for name in ["LOCAL_VLLM_BASE_URL", "EMBEDDING_DEVICE", "DOTENV_EMPTY", "DOTENV_EQUALS"]:
        monkeypatch.delenv(name, raising=False)
    (tmp_path / ".env").write_text("# 注释\n\nINVALID\nLOCAL_VLLM_MODEL=file-model\n"
        "LOCAL_VLLM_BASE_URL = 'http://local:8000/v1'\nEMBEDDING_DEVICE=\"cpu\"\n"
        "DOTENV_EMPTY=\nDOTENV_EQUALS='a=b'\n")
    config = load_config()
    assert config.llm.providers["local_vllm"]["model"] == "already-exported"
    assert config.llm.providers["local_vllm"]["base_url"] == "http://local:8000/v1"
    assert config.retrieval.embedding_device == "cpu"
    import os
    assert os.environ["DOTENV_EMPTY"] == "" and os.environ["DOTENV_EQUALS"] == "a=b"


def test_dotenv_repository_fallback(tmp_path, monkeypatch):
    import scholar_harness.config as module

    monkeypatch.setattr(module, "__file__", str(tmp_path / "src/scholar_harness/config.py"))
    monkeypatch.delenv("DOTENV_ROOT_ONLY", raising=False)
    (tmp_path / ".env").write_text("DOTENV_ROOT_ONLY=root-value\n")
    cwd = tmp_path / "nested"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    load_dotenv_file()
    import os
    assert os.environ["DOTENV_ROOT_ONLY"] == "root-value"


@pytest.mark.parametrize("arguments", [{"query": "检索"}, '{"query":"检索"}'])
def test_qwen_tool_parser_keeps_content_and_multiple_calls(arguments):
    block = json.dumps({"name": "search_docs", "arguments": arguments}, ensure_ascii=False)
    content, calls = parse_tool_calls(f"先检索\n<tool_call>{block}</tool_call>\n然后阅读<tool_call>{block}</tool_call>")
    assert "先检索" in content and "然后阅读" in content and "<tool_call>" not in content
    assert len(calls) == 2 and calls[0]["id"] != calls[1]["id"]
    assert calls[0]["type"] == "function"
    assert json.loads(calls[0]["function"]["arguments"]) == {"query": "检索"}


@pytest.mark.parametrize("text", ["普通回答", "<tool_call>not json</tool_call>", "<tool_call>[]</tool_call>"])
def test_parser_preserves_plain_or_invalid_blocks(text):
    assert parse_tool_calls(text) == (text, [])


class TinyTokenizer:
    """替身保留模板参数，输入三个 Token、生成两个 Token，精确验证用量。"""
    eos_token_id = 0
    text = "本地回答"

    def apply_chat_template(self, messages, **kwargs):
        self.messages, self.options = messages, kwargs
        return "prompt"

    def __call__(self, prompt, **kwargs):
        class Batch(dict):
            def to(self, device):
                return self
        return Batch(input_ids=torch.tensor([[1, 2, 3]]), attention_mask=torch.ones((1, 3)))

    def decode(self, tokens, **kwargs):
        assert len(tokens) == 2
        return self.text


class TinyModel:
    """并发计数只用于证明服务端锁覆盖整个生成调用。"""
    active = 0
    peak = 0

    def generate(self, input_ids, **kwargs):
        self.kwargs = kwargs
        self.active += 1
        self.peak = max(self.peak, self.active)
        time.sleep(0.01)
        self.active -= 1
        return torch.cat([input_ids, torch.tensor([[4, 5]])], dim=1)


def test_fastapi_health_models_generation_usage_tools_json_and_lock():
    tokenizer, model = TinyTokenizer(), TinyModel()
    with TestClient(create_app(model, tokenizer, device="cpu")) as client:
        assert client.get("/health").json() == {"status": "ok", "model": MODEL, "device": "cpu"}
        assert client.get("/v1/models").json()["data"][0]["id"] == MODEL
        request = {"model": MODEL, "messages": [{"role": "user", "content": "你好"}], "max_tokens": 8}
        response = client.post("/v1/chat/completions", json=request).json()
        assert response["usage"] == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
        assert response["choices"][0]["message"]["content"] == "本地回答"
        assert "tools" not in tokenizer.options and model.kwargs["do_sample"] is False
        with ThreadPoolExecutor(max_workers=4) as pool:
            assert all(r.status_code == 200 for r in pool.map(
                lambda _: client.post("/v1/chat/completions", json=request), range(4)))
        assert model.peak == 1
        tools = [{"type": "function", "function": {"name": "search_docs", "parameters": {"type": "object"}}}]
        tokenizer.text = '<tool_call>{"name":"search_docs","arguments":{"query":"RAG"}}</tool_call>'
        result = client.post("/v1/chat/completions", json={**request, "tools": tools, "temperature": 0.2}).json()
        assert result["choices"][0]["finish_reason"] == "tool_calls"
        assert tokenizer.options["tools"] == tools and model.kwargs["temperature"] == 0.2
        history = [request["messages"][0], result["choices"][0]["message"],
                   {"role": "tool", "content": "证据", "tool_call_id": "call-test"}]
        tokenizer.text = '{"answer":"有效"}'
        assert client.post("/v1/chat/completions", json={**request, "messages": history,
            "response_format": {"type": "json_object"}}).status_code == 200
        assert tokenizer.messages[2]["tool_calls"][0]["function"]["arguments"] == {"query": "RAG"}
        tokenizer.text = "invalid"
        assert client.post("/v1/chat/completions", json={**request,
            "response_format": {"type": "json_object"}}).status_code == 422


@pytest.mark.parametrize("arguments", ["", "{bad", "[]", "null", '"text"', "42"])
def test_historical_invalid_tool_arguments_are_normalized_for_template(arguments):
    """Harness 参数报错恢复后的历史调用仍可生成下一轮，模板始终收到对象。"""
    tokenizer = TinyTokenizer()
    history = [{"role": "user", "content": "检索论文"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call-test", "type": "function", "function": {
                "name": "search_docs", "arguments": arguments}}]},
        {"role": "tool", "tool_call_id": "call-test",
         "content": '{"error":"invalid_arguments"}'}]
    with TestClient(create_app(TinyModel(), tokenizer, device="cpu")) as client:
        response = client.post("/v1/chat/completions", json={"model": MODEL, "messages": history})
    assert response.status_code == 200
    calls = [call for message in tokenizer.messages for call in message.get("tool_calls", [])]
    assert len(calls) == 1
    assert all(isinstance(call["function"]["arguments"], dict) for call in calls)
    assert calls[0]["function"]["arguments"] == {"raw": arguments}


def make_question(qid, **fields):
    return EvalQuestion(qid=qid, dataset="scholar_bench", split="dev", question="问题", gold_answers=[], **fields)


@pytest.mark.parametrize("dataset", ["scholar_bench_conflict", "scholar_bench_unanswerable"])
def test_balanced_boundary_pilot(dataset):
    questions = [make_question(str(i), is_unanswerable=i < 20,
        metadata={"has_conflict": i < 20}) for i in range(30)]
    selected = select_pilot_questions(questions, dataset)
    assert len(selected) == 10 and sum(q.is_unanswerable for q in selected) == 7
    assert [q.qid for q in selected] == [str(i) for i in range(7)] + ["20", "21", "22"]


def test_pilot_preserves_complete_sessions_and_dev_limits():
    questions = [make_question(f"s{s}t{t}", metadata={"session_id": str(s), "turn_index": t})
                 for t in reversed(range(4)) for s in range(5)]
    selected = select_pilot_questions(questions, "scholar_bench_multi_turn")
    assert len(selected) == 12
    assert [q.qid for q in selected[:4]] == [f"s0t{t}" for t in range(4)]
    assert len(select_pilot_questions(questions, "scholar_bench_multi_turn", 1)) == 4
    assert len(select_pilot_questions(questions, "hybridqa", 2)) == 2


def test_chinese_report_labels_mock_and_missing_results(tmp_path):
    path = tmp_path / "report.md"
    write_report(path, {"mock": {"b5": {"hybridqa": {"n": 2, "exact_match": 0.5}}}})
    report = path.read_text()
    assert "DeepSeek API" in report and "本地 RTX 4090 Qwen2.5-7B-Instruct" in report
    assert "mock，不代表真实模型" in report and "未运行" in report and "不适用" in report
    assert "| B5 | 离线模拟" in report and "| 2 | 0.500 |" in report


@pytest.mark.parametrize("parallel", [False, True])
def test_pilot_orchestration_routes_selectors_and_retrieval_device(tmp_path, monkeypatch, parallel):
    calls = []
    for dataset, (split, _) in SLICES.items():
        boundary = dataset.startswith("scholar_bench_")
        directory = tmp_path / ("scholar_bench/boundary" if boundary else dataset)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{split}.jsonl").write_text("fixture")

    def fake_eval(argv, **kwargs):
        assert kwargs["retrieval_device"] == "cpu"
        assert kwargs["setup_lock"] is not None and callable(kwargs["question_selector"])
        calls.append((argv[argv.index("--system") + 1], argv[argv.index("--dataset") + 1]))
        return {"n": 1, "total_cost_rmb": 0}

    monkeypatch.setattr("eval.run_real_pilot.run_eval", fake_eval)
    # 两个后端都由 fake_eval 替代，验证双线程编排时仍不会发出任何付费请求。
    options = ["--providers", "local_vllm", "deepseek_api", "--data-dir", str(tmp_path), "--retrieval-device", "cpu",
               "--output-dir", str(tmp_path / "runs"), "--report", str(tmp_path / "report.md")]
    result = run_pilot(options + (["--parallel"] if parallel else []))
    assert len(calls) == 58 and ("b2", "qasper") not in calls
    assert result["local_vllm"]["b5"]["hybridqa"]["total_cost_rmb"] == 0


def test_model_resolution_prefers_existing_directory(tmp_path):
    assert resolve_model_path(str(tmp_path)) == str(tmp_path)


def test_modelscope_disk_cache_resolves_without_sdk_or_download(tmp_path, monkeypatch):
    """完整 ModelScope 磁盘缓存无需导入下载 SDK，离线虚拟环境也能启动。"""
    import sys

    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    path = tmp_path / ".cache/modelscope/hub/models" / MODEL
    path.mkdir(parents=True)
    for name in ["config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors"]:
        (path / name).write_text("{}")
    monkeypatch.setitem(sys.modules, "modelscope", None)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    assert resolve_model_path(MODEL) == str(path)


def test_local_model_path_accepts_name_and_qwen_alias():
    """请求别名都使用同一份已加载模型，未知模型名仍然返回明确 404。"""
    path = "/offline/models/Qwen2.5-7B-Instruct"
    with TestClient(create_app(TinyModel(), TinyTokenizer(), model_name=path, device="cpu")) as client:
        for alias in [path, "Qwen2.5-7B-Instruct", MODEL]:
            result = client.post("/v1/chat/completions", json={"model": alias,
                "messages": [{"role": "user", "content": "你好"}]})
            assert result.status_code == 200 and result.json()["model"] == path
        assert client.post("/v1/chat/completions", json={"model": "unknown-model",
            "messages": []}).status_code == 404


def test_incomplete_download_is_not_treated_as_cached_weights(tmp_path):
    """目录与分片索引存在仍不算下载完成，防止中断续传时直接加载残缺权重。"""
    for name in ["config.json", "tokenizer_config.json", "tokenizer.json"]:
        (tmp_path / name).write_text("{}")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"layer1": "shard1.safetensors", "layer2": "shard2.safetensors"}}))
    (tmp_path / "shard1.safetensors").write_bytes(b"complete")
    (tmp_path / "shard2.safetensors.incomplete").write_bytes(b"partial")
    assert not cache_is_complete(tmp_path)
    (tmp_path / "shard2.safetensors").write_bytes(b"complete")
    assert cache_is_complete(tmp_path)


@pytest.mark.parametrize("mirror", [False, True])
def test_model_resolution_uses_modelscope_then_mirror_without_network(monkeypatch, mirror):
    """模拟缓存缺失和镜像故障，确保下载回退不会误触真实网络。"""
    import sys
    from types import SimpleNamespace

    calls = []

    def hf_download(name, **kwargs):
        calls.append(kwargs)
        if kwargs.get("local_files_only"):
            raise OSError("offline cache miss")
        return "mirror-path"

    def ms_download(name, **kwargs):
        if kwargs.get("local_files_only") or mirror:
            raise OSError("modelscope miss")
        return "modelscope-path"

    monkeypatch.setattr("huggingface_hub.snapshot_download", hf_download)
    monkeypatch.setitem(sys.modules, "modelscope", SimpleNamespace(snapshot_download=ms_download))
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    assert resolve_model_path("test/model") == ("mirror-path" if mirror else "modelscope-path")
    if mirror:
        assert calls[-1]["endpoint"] == "https://hf-mirror.com"


def test_pilot_script_can_run_directly_from_terminal(tmp_path):
    """主人直接运行脚本时，也能找到仓库中的 eval 包；帮助命令不执行任何模型调用。"""
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "eval/run_real_pilot.py"
    result = subprocess.run([sys.executable, str(script), "--help"], cwd=tmp_path,
                            capture_output=True, text=True, check=True)
    assert "--providers" in result.stdout and "开发试跑" in result.stdout


def test_loopback_llm_client_bypasses_invalid_system_proxy(tmp_path, monkeypatch):
    """用真实本地 HTTP 响应验证代理绕过，完全不接触云端端点。"""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from scholar_harness.config import ScholarConfig
    from scholar_harness.llm import UnifiedLLMClient

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            payload = json.dumps({"model": MODEL, "choices": [{"index": 0,
                "message": {"role": "assistant", "content": "本机直连"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    for name in ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"]:
        monkeypatch.setenv(name, "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "")
    monkeypatch.setenv("no_proxy", "")
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        config = ScholarConfig()
        config.llm.providers["local_vllm"]["base_url"] = f"http://127.0.0.1:{server.server_port}/v1"
        config.llm.cache_path = str(tmp_path / "responses.sqlite3")
        result = UnifiedLLMClient("local_vllm", config=config).chat([{"role": "user", "content": "你好"}])
        assert result.content == "本机直连" and result.usage.completion_tokens == 1 and result.cost_rmb == 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
