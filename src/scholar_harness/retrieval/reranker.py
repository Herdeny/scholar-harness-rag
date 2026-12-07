"""Local BGE cross-encoder with explicit sigmoid calibration."""

import logging
import os
from pathlib import Path
from typing import Sequence

import numpy as np

logger = logging.getLogger(__name__)


def resolve_reranker_path(model_name: str) -> str:
    """Resolve offline caches first, then ModelScope, then HuggingFace/mirror.

    Downloads are weights only; inference never calls a paid cloud API. Avoid
    changing global proxy/environment settings in a shared inference process.
    """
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
        except Exception:  # ModelScope cache-miss classes vary between releases.
            pass
        return ms_download(model_name)
    except Exception as exc:  # Download errors are the intended fallback boundary.
        logger.warning("ModelScope resolution failed (%s); trying HuggingFace", type(exc).__name__)
    try:
        return snapshot_download(model_name, endpoint=os.getenv("HF_ENDPOINT", "https://huggingface.co"),
                                 etag_timeout=10)
    except (OSError, ValueError) as exc:
        logger.warning("HuggingFace resolution failed (%s); trying mirror", type(exc).__name__)
        return snapshot_download(model_name, endpoint="https://hf-mirror.com", etag_timeout=10,
                                 proxies={"http": "http://127.0.0.1:7890", "https": "http://127.0.0.1:7890"})


class BGEReranker:
    def __init__(self, model_name="BAAI/bge-reranker-v2-m3", device=None,
                 batch_size=32, max_length=1024, use_fp16=True):
        self.model_name = model_name
        self.device = device or os.getenv("RERANK_DEVICE", "cuda:0")
        self.batch_size = batch_size
        self.max_length = max_length
        self.use_fp16 = use_fp16
        self._model = None

    def _load(self):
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
        if not texts:
            return []
        import torch

        logits = np.asarray(self._load().predict([(query, text) for text in texts],
            batch_size=self.batch_size, activation_fn=torch.nn.Identity(),
            convert_to_numpy=True, show_progress_bar=False), dtype=np.float64).reshape(-1)
        if len(logits) != len(texts) or not np.isfinite(logits).all():
            raise ValueError("Cross-encoder returned invalid logits")
        # Stable sigmoid, evaluated in float64 even when inference uses fp16.
        return np.exp(-np.logaddexp(0.0, -logits)).tolist()
