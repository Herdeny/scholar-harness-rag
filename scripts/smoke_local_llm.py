"""本地 4090 烟测：下载权重、bf16 加载、32 Token 生成、显存释放均留下可复现证据。"""

import argparse
import gc
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from scripts.serve_local_llm import MODEL, resolve_model_path


def main(argv=None):
    """零付费调用；CUDA 时间同步后计量，退出前主动释放本进程的模型和缓存。"""
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=Path("eval/runs/m3_local_smoke.json"))
    parser.add_argument("--check-api", action="store_true", help="额外验证真实模型的 JSON 与原生工具调用接口")
    args = parser.parse_args(argv)
    free_gib = shutil.disk_usage(Path.home()).free / 1024 ** 3
    if free_gib <= 250:
        raise RuntimeError(f"权重下载前要求剩余磁盘超过 250 GiB，当前 {free_gib:.1f} GiB")
    path = resolve_model_path(args.model)
    torch.cuda.set_device(args.device)
    torch.cuda.reset_peak_memory_stats(args.device)
    evidence = {"created_at": datetime.now(UTC).isoformat(), "model": args.model,
        "cached_path": str(Path(path).resolve()),
        "device": torch.cuda.get_device_name(args.device), "dtype": "bfloat16",
        "torch_version": torch.__version__, "transformers_version": transformers.__version__,
        "disk_free_before_gib": free_gib, "cloud_cost_rmb": 0.0}
    model = tokenizer = inputs = output = app = client = None
    try:
        start = perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16,
            device_map=None, local_files_only=True).to(args.device).eval()
        torch.cuda.synchronize(args.device)
        evidence["load_seconds"] = perf_counter() - start
        evidence["loaded_vram_gib"] = torch.cuda.memory_allocated(args.device) / 1024 ** 3
        evidence["loaded_reserved_vram_gib"] = torch.cuda.memory_reserved(args.device) / 1024 ** 3
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": "请用一句话解释检索增强生成。"}],
            tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(args.device)
        start = perf_counter()
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=32, do_sample=False,
                                    pad_token_id=tokenizer.eos_token_id)
        torch.cuda.synchronize(args.device)
        evidence["generation_seconds"] = perf_counter() - start
        evidence["prompt_tokens"] = inputs["input_ids"].shape[-1]
        evidence["completion_tokens"] = output.shape[-1] - evidence["prompt_tokens"]
        evidence["reply"] = tokenizer.decode(output[0, evidence["prompt_tokens"]:], skip_special_tokens=True)
        evidence["peak_vram_gib"] = torch.cuda.max_memory_allocated(args.device) / 1024 ** 3
        assert next(model.parameters()).dtype == torch.bfloat16
        assert evidence["reply"].strip(), "本地模型未生成有效回复"
        if args.check_api:
            from fastapi.testclient import TestClient
            from scripts.serve_local_llm import create_app

            app = create_app(model, tokenizer, model_name=args.model, device=args.device)
            with TestClient(app) as client:
                evidence["health"] = client.get("/health").json()
                tools = [{"type": "function", "function": {"name": "search_docs",
                    "description": "检索论文", "parameters": {"type": "object", "properties": {
                        "query": {"type": "string"}}, "required": ["query"]}}}]
                response = client.post("/v1/chat/completions", json={"model": args.model, "max_tokens": 128,
                    "messages": [{"role": "user", "content": "请调用 search_docs 查询 RAG，不要直接回答。"}],
                    "tools": tools})
                response.raise_for_status()
                evidence["tool_response"] = response.json()
                assistant = evidence["tool_response"]["choices"][0]["message"]
                assert assistant.get("tool_calls")
                response = client.post("/v1/chat/completions", json={"model": args.model, "max_tokens": 64,
                    "messages": [{"role": "user", "content": "请调用 search_docs 查询 RAG，不要直接回答。"},
                        assistant, {"role": "tool", "tool_call_id": assistant["tool_calls"][0]["id"],
                            "content": "检索结果：检索增强生成先检索外部文档，再根据文档回答问题。"}]})
                response.raise_for_status()
                evidence["tool_followup_response"] = response.json()
                response = client.post("/v1/chat/completions", json={"model": args.model, "max_tokens": 64,
                    "messages": [{"role": "user", "content": '请输出 JSON 对象，含 status 字段，值为 ok。'}],
                    "response_format": {"type": "json_object"}})
                response.raise_for_status()
                evidence["json_response"] = response.json()
            evidence["peak_vram_gib"] = torch.cuda.max_memory_allocated(args.device) / 1024 ** 3
    finally:
        # 测试客户端的响应可能间接保留应用引用；先把参数迁回 CPU，再清理引用与显存缓存。
        if model is not None:
            model.to("cpu")
        model = tokenizer = inputs = output = app = client = response = None
        gc.collect()
        # PyTorch 2.6 的 cuBLAS 句柄会保留约 16 MiB 工作区，empty_cache 本身不会释放它。
        torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(args.device)
        evidence["released_vram_bytes"] = torch.cuda.memory_allocated(args.device)
        evidence["released_reserved_vram_bytes"] = torch.cuda.memory_reserved(args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evidence, ensure_ascii=False, indent=2))
    return evidence


if __name__ == "__main__":
    main()
