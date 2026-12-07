"""本地 BGE 交叉编码精排，将原始 logit 显式映射到 0..1 相关性分数。"""

import logging
import os
from pathlib import Path
from typing import Sequence

import numpy as np

logger = logging.getLogger(__name__)


def resolve_reranker_path(model_name: str) -> str:
    """先查本地目录与离线缓存，再依次尝试 ModelScope、HuggingFace 和镜像。

    只下载模型权重，推理不调用付费 API；不修改共享进程的全局代理或环境变量。"""
    from huggingface_hub import snapshot_download

    if Path(model_name).is_dir():
        return model_name
    try:
        return snapshot_download(model_name, local_files_only=True)
    except OSError:
        pass
    try:
        from modelscope import snapshot_download as ms_download

        try:
            return ms_download(model_name, local_files_only=True)
        except Exception:  # ModelScope 各版本的缓存未命中异常类型不同。
            pass
        return ms_download(model_name)
    except Exception as exc:  # 下载失败时才切换备用来源。
        logger.warning("ModelScope resolution failed (%s); trying HuggingFace", type(exc).__name__)
    try:
        return snapshot_download(model_name, endpoint=os.getenv("HF_ENDPOINT", "https://huggingface.co"),
                                 etag_timeout=10)
    except (OSError, ValueError) as exc:
        logger.warning("HuggingFace resolution failed (%s); trying mirror", type(exc).__name__)
        return snapshot_download(model_name, endpoint="https://hf-mirror.com", etag_timeout=10,
                                 proxies={"http": "http://127.0.0.1:7890", "https": "http://127.0.0.1:7890"})


class BGEReranker:
    """对查询与候选文本成对编码，输出可用于 CRAG 阈值分级的 sigmoid 分数。"""
    def __init__(self, model_name="BAAI/bge-reranker-v2-m3", device=None,
                 batch_size=32, max_length=1024, use_fp16=True):
        """保存模型、设备、批量和长度选项，首次打分时才加载权重。"""
        self.model_name = model_name
        self.device = device or os.getenv("RERANK_DEVICE", "cuda:0")
        self.batch_size = batch_size
        self.max_length = max_length
        self.use_fp16 = use_fp16
        self._model = None

    def _load(self):
        """加载原始 logit 输出的 CrossEncoder，CUDA 可启用半精度以减少显存占用。"""
        if self._model is None:
            import torch
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(resolve_reranker_path(self.model_name), device=self.device,
                max_length=self.max_length, local_files_only=True, activation_fn=torch.nn.Identity())
            if self.use_fp16 and self.device.startswith("cuda"):
                model.half()
            self._model = model
        return self._model

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """批量预测查询/文本对，再显式做一次 sigmoid；空列表不触发模型加载。"""
        if not texts:
            return []
        import torch

        logits = np.asarray(self._load().predict([(query, text) for text in texts],
            batch_size=self.batch_size, activation_fn=torch.nn.Identity(),
            convert_to_numpy=True, show_progress_bar=False), dtype=np.float64).reshape(-1)
        # sigmoid(x)=exp(-log(1+exp(-x)))；logaddexp 避免极端 logit 溢出。
        # 即使模型用 fp16 推理，此处也转 float64 计算，且只做一次 sigmoid。
        return np.exp(-np.logaddexp(0.0, -logits)).tolist()
