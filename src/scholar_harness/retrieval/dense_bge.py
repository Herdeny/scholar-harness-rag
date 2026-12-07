"""Lazy local BGE-M3 inference and a persistent exact cosine index."""

import json
import os
from pathlib import Path
from typing import Sequence

import numpy as np

from .types import ChunkRecord, DenseEncoderProtocol, ScoredChunk


def normalize_vectors(vectors, *, rows: int | None = None) -> np.ndarray:
    values = np.array(vectors, dtype=np.float32, copy=True, order="C")
    if values.ndim != 2 or not np.isfinite(values).all() or (rows is not None and len(values) != rows):
        raise ValueError("Encoder must return a finite 2D matrix with one row per text")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, np.finfo(np.float32).tiny)


class BGEM3Encoder:
    def __init__(self, model_name="BAAI/bge-m3", device=None, batch_size=32,
                 max_length=1024, use_fp16=True):
        self.model_name = model_name
        self.device = device or os.getenv("EMBEDDING_DEVICE", "cuda:0")
        self.batch_size = batch_size
        self.max_length = max_length
        self.use_fp16 = use_fp16
        self._model = None
        self.cache_key = f"{model_name}:normalized-dense:max_length={max_length}"

    def _load(self):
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
        if not texts:
            return np.empty((0, 1024), dtype=np.float32)
        vectors = self._load().encode(list(texts), batch_size=self.batch_size,
            convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        return normalize_vectors(vectors, rows=len(texts))


class FaissDenseIndex:
    def __init__(self, index_dir: str | Path, encoder: DenseEncoderProtocol):
        self.index_dir = Path(index_dir)
        self.encoder = encoder
        self.index = None
        self.chunks: list[ChunkRecord] = []

    @property
    def encoder_key(self) -> str:
        return str(getattr(self.encoder, "cache_key",
                           f"{type(self.encoder).__module__}.{type(self.encoder).__qualname__}"))

    def build(self, chunks: Sequence[ChunkRecord], *, source_sha256="") -> None:
        import faiss

        self.chunks = list(chunks)
        # An empty corpus still has a valid, reloadable index; inference is lazy.
        vectors = (normalize_vectors(self.encoder.encode([self.document_text(c) for c in chunks]), rows=len(chunks))
                   if chunks else np.empty((0, 1024), dtype=np.float32))
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_dir / "dense.faiss"))
        (self.index_dir / "chunk_ids.json").write_text(json.dumps([c.chunk_id for c in chunks]), encoding="utf-8")
        # Manifest written last: absence signals an interrupted build.
        (self.index_dir / "index_meta.json").write_text(json.dumps({
            "format_version": 1, "dimension": vectors.shape[1], "count": len(chunks),
            "source_sha256": source_sha256, "encoder_key": self.encoder_key,
        }), encoding="utf-8")

    @staticmethod
    def document_text(chunk: ChunkRecord) -> str:
        return "\n".join(part for part in (chunk.title, chunk.section_path, chunk.text) if part)

    def load(self, chunks: Sequence[ChunkRecord]) -> None:
        import faiss

        meta = json.loads((self.index_dir / "index_meta.json").read_text(encoding="utf-8"))
        ids = json.loads((self.index_dir / "chunk_ids.json").read_text(encoding="utf-8"))
        records = {c.chunk_id: c for c in chunks}
        if len(set(ids)) != len(ids) or set(ids) != set(records):
            raise ValueError("Dense index chunk IDs do not match SQLite metadata")
        if meta["format_version"] != 1 or meta["encoder_key"] != self.encoder_key:
            raise ValueError("Dense index encoder or format changed; rebuild required")
        index = faiss.read_index(str(self.index_dir / "dense.faiss"))
        if (not isinstance(index, faiss.IndexFlatIP) or index.ntotal != len(ids)
                or index.d != meta["dimension"] or meta["count"] != len(ids)):
            raise ValueError("Invalid dense index shape or metric")
        self.index = index
        self.chunks = [records[chunk_id] for chunk_id in ids]

    def search(self, query: str, top_k=25, paper_ids=None, section_types=None) -> list[ScoredChunk]:
        if self.index is None:
            raise RuntimeError("Dense index has not been built or loaded")
        if top_k <= 0 or not query.strip():
            return []
        paper_set = set(paper_ids) if paper_ids is not None else None
        section_set = set(section_types) if section_types is not None else None
        eligible = [i for i, chunk in enumerate(self.chunks)
                    if (paper_set is None or chunk.paper_id in paper_set)
                    and (section_set is None or chunk.section_type in section_set)]
        if not eligible:
            return []
        vector = normalize_vectors(self.encoder.encode([query]), rows=1)
        if vector.shape[1] != self.index.d:
            raise ValueError("Query embedding dimension differs from persisted index")
        if paper_ids is not None or section_types is not None:
            # Exact subset scoring avoids the filtered-recall hole of fixed
            # oversampling and uses no corpus-sized dense copy per request.
            blocks = []
            for start in range(0, len(eligible), 4096):
                ids = np.asarray(eligible[start:start + 4096], dtype=np.int64)
                vectors = self.index.reconstruct_batch(ids)
                blocks.extend(zip(ids.tolist(), (vectors @ vector[0]).tolist()))
        else:
            # Fetch all FlatIP scores to make ties at the top-k boundary stable.
            scores, ids = self.index.search(vector, self.index.ntotal)
            blocks = list(zip(ids[0].tolist(), scores[0].tolist()))
        blocks.sort(key=lambda pair: (-pair[1], self.chunks[pair[0]].chunk_id))
        return [ScoredChunk(**self.chunks[index].model_dump(), final_score=float(score),
                            dense_score=float(score), dense_rank=rank)
                for rank, (index, score) in enumerate(blocks[:top_k], 1)]
