"""延迟加载本地 BGE-M3，用归一化向量和 FAISS 精确内积完成余弦检索。"""

import json
import os
from pathlib import Path
from typing import Sequence

import numpy as np

from .types import ChunkRecord, ScoredChunk


def normalize_vectors(vectors) -> np.ndarray:
    """转换为连续 float32 并逐行做 L2 归一化；用极小正数避免零向量除零。"""
    values = np.asarray(vectors, dtype=np.float32, order="C")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, np.finfo(np.float32).tiny)


class BGEM3Encoder:
    """本地稠密编码器；设备可配置，首次编码时才加载模型权重。"""
    def __init__(self, model_name="BAAI/bge-m3", device=None, batch_size=32,
                 max_length=1024, use_fp16=True):
        """保存批量、截断长度和半精度选项；编码配置标识用于判断旧索引是否可复用。"""
        self.model_name = model_name
        self.device = device or os.getenv("EMBEDDING_DEVICE", "cuda:0")
        self.batch_size = batch_size
        self.max_length = max_length
        self.use_fp16 = use_fp16
        self._model = None
        self.cache_key = f"{model_name}:normalized-dense:max_length={max_length}"

    def _load(self):
        """先找本地目录或 HuggingFace 缓存，缺失才下载；CUDA 上可转半精度推理。"""
        if self._model is None:
            from huggingface_hub import snapshot_download
            from sentence_transformers import SentenceTransformer

            try:
                path = (self.model_name if Path(self.model_name).is_dir() else
                        snapshot_download(self.model_name, local_files_only=True))
            except OSError:
                path = snapshot_download(self.model_name)
            model = SentenceTransformer(path, device=self.device, local_files_only=True)
            model.max_seq_length = self.max_length
            if self.use_fp16 and self.device.startswith("cuda"):
                model.half()
            self._model = model
        return self._model

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """分批编码并统一返回归一化 float32；空输入无需加载模型。"""
        if not texts:
            return np.empty((0, 1024), dtype=np.float32)
        vectors = self._load().encode(list(texts), batch_size=self.batch_size,
            convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        return normalize_vectors(vectors)


class FaissDenseIndex:
    """持久化精确 IndexFlatIP，并用独立 ID 列表保持向量位置和原文块对应。"""
    def __init__(self, index_dir: str | Path, encoder):
        """注入编码器并保存路径；build 或 load 完成后才可检索。"""
        self.index_dir = Path(index_dir)
        self.encoder = encoder
        self.index = None
        self.chunks: list[ChunkRecord] = []

    @property
    def encoder_key(self) -> str:
        """优先使用编码器自己的配置标识，否则用类全名标识，便于校验索引兼容性。"""
        return str(getattr(self.encoder, "cache_key",
                           f"{type(self.encoder).__module__}.{type(self.encoder).__qualname__}"))

    def build(self, chunks: Sequence[ChunkRecord], *, source_sha256="") -> None:
        """编码标题、章节和正文，写出向量与块 ID，最后写清单作为构建完成标记。"""
        import faiss

        self.chunks = list(chunks)
        # 空语料也生成合法可重载索引，无需为此加载模型。
        vectors = (normalize_vectors(self.encoder.encode([self.document_text(c) for c in chunks]))
                   if chunks else np.empty((0, 1024), dtype=np.float32))
        # 文档与查询都已 L2 归一化，所以内积等于余弦相似度，无需近似索引。
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_dir / "dense.faiss"))
        (self.index_dir / "chunk_ids.json").write_text(json.dumps([c.chunk_id for c in chunks]), encoding="utf-8")
        # 清单最后落盘：缺少清单意味着构建未完成，下次需要重建。
        (self.index_dir / "index_meta.json").write_text(json.dumps({
            "format_version": 1, "dimension": vectors.shape[1], "count": len(chunks),
            "source_sha256": source_sha256, "encoder_key": self.encoder_key,
        }), encoding="utf-8")

    @staticmethod
    def document_text(chunk: ChunkRecord) -> str:
        """将非空标题、章节路径和正文拼接为模型输入，补充段落的文献语境。"""
        return "\n".join(part for part in (chunk.title, chunk.section_path, chunk.text) if part)

    def load(self, chunks: Sequence[ChunkRecord]) -> None:
        """读取 FAISS 和 ID 顺序，再按 ID 关联元数据，避免依赖外部块列表顺序。"""
        import faiss

        ids = json.loads((self.index_dir / "chunk_ids.json").read_text(encoding="utf-8"))
        records = {c.chunk_id: c for c in chunks}
        self.index = faiss.read_index(str(self.index_dir / "dense.faiss"))
        self.chunks = [records[chunk_id] for chunk_id in ids]

    def search(self, query: str, top_k=25, paper_ids=None, section_types=None) -> list[ScoredChunk]:
        """先筛元数据再精确计算候选内积，按分数降序、块 ID 升序稳定返回 Top-K。"""
        if not query.strip():
            return []
        paper_set = set(paper_ids) if paper_ids is not None else None
        section_set = set(section_types) if section_types is not None else None
        eligible = [i for i, chunk in enumerate(self.chunks)
                    if (paper_set is None or chunk.paper_id in paper_set)
                    and (section_set is None or chunk.section_type in section_set)]
        if not eligible:
            return []
        vector = normalize_vectors(self.encoder.encode([query]))
        if paper_ids is not None or section_types is not None:
            # 对全部合格块做精确内积，避免“先取全库 Top-N 再过滤”漏掉范围内的好结果。
            # 每次只重建 4096 个向量，避免为请求复制整库稠密矩阵。
            blocks = []
            for start in range(0, len(eligible), 4096):
                ids = np.asarray(eligible[start:start + 4096], dtype=np.int64)
                vectors = self.index.reconstruct_batch(ids)
                blocks.extend(zip(ids.tolist(), (vectors @ vector[0]).tolist()))
        else:
            # 取全库精确分数后统一按 ID 打破平分，确保 Top-K 边界结果可复现。
            scores, ids = self.index.search(vector, self.index.ntotal)
            blocks = list(zip(ids[0].tolist(), scores[0].tolist()))
        blocks.sort(key=lambda pair: (-pair[1], self.chunks[pair[0]].chunk_id))
        return [ScoredChunk(**self.chunks[index].model_dump(), final_score=float(score),
                            dense_score=float(score), dense_rank=rank)
                for rank, (index, score) in enumerate(blocks[:top_k], 1)]
