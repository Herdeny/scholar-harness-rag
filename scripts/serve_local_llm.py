"""用 Transformers 串行驱动本机 GPU，提供 Qwen 原生工具调用的 OpenAI 兼容接口。"""

import argparse
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException

MODEL = "Qwen/Qwen2.5-7B-Instruct"


def cache_is_complete(path):
    """下载中断后目录也可能存在；分片和分词器齐全才算可直接加载的离线缓存。"""
    path = Path(path)
    weights = [path / "model.safetensors"]
    index = path / "model.safetensors.index.json"
    if index.is_file():
        weights = [path / name for name in set(json.loads(index.read_text())["weight_map"].values())]
    return ((path / "config.json").is_file() and (path / "tokenizer_config.json").is_file()
            and (path / "tokenizer.json").is_file() and bool(weights)
            and all(weight.is_file() for weight in weights))


def resolve_model_path(model_name):
    """先查本地目录与 ModelScope 磁盘缓存，再查 HF 缓存并按镜像顺序下载。"""
    if Path(model_name).is_dir():
        return str(Path(model_name).resolve())
    # 直接检查磁盘，离线缓存可在未安装 ModelScope SDK 的虚拟环境中复用。
    cached = Path.home() / ".cache/modelscope/hub/models" / model_name
    if cache_is_complete(cached):
        return str(cached)
    from huggingface_hub import snapshot_download

    try:
        path = snapshot_download(model_name, local_files_only=True)
        if cache_is_complete(path):
            return path
    except OSError:
        pass
    try:
        from modelscope import snapshot_download as ms_download

        try:
            path = ms_download(model_name, local_files_only=True)
            if cache_is_complete(path):
                return path
        except Exception:  # 缓存缺失异常随 ModelScope 版本不同，允许转入正常下载。
            pass
        return ms_download(model_name)
    except Exception:  # 下载镜像不可达或未安装 ModelScope 时，回退到 HF 镜像。
        return snapshot_download(model_name, endpoint=os.getenv("HF_ENDPOINT", "https://hf-mirror.com"))


def parse_tool_calls(text):
    """保留普通正文，把 Qwen 的工具 JSON 转成 OpenAI 函数调用；坏块原样保留。"""
    calls = []

    def convert(match):
        try:
            call = json.loads(match.group(1))
        except json.JSONDecodeError:
            return match.group(0)
        if not isinstance(call, dict) or not isinstance(call.get("name"), str):
            return match.group(0)
        arguments = call.get("arguments", {})
        calls.append({"id": "call_" + uuid.uuid4().hex, "type": "function", "function": {
            "name": call["name"], "arguments": arguments if isinstance(arguments, str)
            else json.dumps(arguments, ensure_ascii=False)}})
        return ""

    content = re.sub(r"<tool_call>\s*(.*?)\s*</tool_call>", convert, text, flags=re.S)
    return content.strip(), calls


def create_app(model, tokenizer, *, model_name=MODEL, device="cuda:0"):
    """模型与分词器可注入替身；同一把锁覆盖分词、生成和解码，避免并发显存峰值。"""
    import torch

    app = FastAPI(title="本地 Qwen OpenAI 服务")
    generation_lock = threading.Lock()

    @app.get("/health")
    def health():
        return {"status": "ok", "model": model_name, "device": device}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model",
            "created": 0, "owned_by": "local"}]}

    @app.post("/v1/chat/completions")
    def completions(request: dict):
        if request.get("stream"):
            raise HTTPException(400, "当前本地服务仅支持非流式响应")
        # 单模型服务兼容完整路径、目录名及默认 Qwen 别名，统一落到已加载权重。
        if request.get("model", model_name) not in {model_name, Path(model_name).name, MODEL}:
            raise HTTPException(404, "模型未加载")
        messages = [dict(message) for message in request["messages"]]
        # Qwen 模板要求历史工具参数为对象；统一客户端传来的参数则是 JSON 字符串。
        for message in messages:
            if message.get("tool_calls"):
                message["tool_calls"] = json.loads(json.dumps(message["tool_calls"]))
                for call in message["tool_calls"]:
                    args = call["function"].get("arguments", {})
                    if isinstance(args, str):
                        # Harness 参数报错恢复后会保留坏调用，历史参数需兜底为模板要求的对象。
                        try:
                            parsed = json.loads(args)
                        except json.JSONDecodeError:
                            parsed = {"raw": args}
                        call["function"]["arguments"] = parsed if isinstance(parsed, dict) else {"raw": args}
        json_mode = (request.get("response_format") or {}).get("type") == "json_object"
        if json_mode:
            messages.insert(0, {"role": "system", "content": "请只输出一个有效 JSON 对象，不要使用 Markdown 代码围栏。"})
        with generation_lock, torch.inference_mode():
            tools = request.get("tools")
            options = {"tools": tools} if tools else {}
            prompt = tokenizer.apply_chat_template(messages, tokenize=False,
                add_generation_prompt=True, **options)
            inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
            prompt_tokens = inputs["input_ids"].shape[-1]
            temperature = request.get("temperature", 0.0)
            options = {"temperature": temperature} if temperature > 0 else {}
            output = model.generate(**inputs, max_new_tokens=request.get("max_tokens", 2048),
                do_sample=temperature > 0, pad_token_id=tokenizer.eos_token_id, **options)
            generated = output[0, prompt_tokens:]
            completion_tokens = len(generated)
            text = tokenizer.decode(generated, skip_special_tokens=True)
        content, calls = parse_tool_calls(text)
        if json_mode and not calls:
            # 不把无效文本伪装成结构化响应；客户端可据此重试或诊断模型能力。
            try:
                valid_object = isinstance(json.loads(content), dict)
            except json.JSONDecodeError:
                valid_object = False
            if not valid_object:
                raise HTTPException(422, "模型未生成有效 JSON 对象")
        message = {"role": "assistant", "content": content}
        if calls:
            message["tool_calls"] = calls
        return {"id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion",
            "created": int(time.time()), "model": model_name,
            "choices": [{"index": 0, "message": message,
                         "finish_reason": "tool_calls" if calls else
                         ("length" if completion_tokens >= request.get("max_tokens", 2048) else "stop")}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                      "total_tokens": prompt_tokens + completion_tokens}}

    return app


def main(argv=None):
    """只在启动服务时下载和加载权重；导入模块及离线测试不触碰模型缓存。"""
    import torch
    import uvicorn
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    print(f"正在解析模型：{args.model}", flush=True)
    path = resolve_model_path(args.model)
    print(f"权重目录：{path}；正在以 bfloat16 加载到 {args.device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16,
        device_map=None, local_files_only=True).to(args.device).eval()
    print(f"模型已就绪，启动本地服务：http://{args.host}:{args.port}", flush=True)
    uvicorn.run(create_app(model, tokenizer, model_name=args.model, device=args.device),
                host=args.host, port=args.port)


if __name__ == "__main__":
    main()
