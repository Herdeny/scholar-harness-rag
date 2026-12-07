"""Weighted reciprocal rank fusion with deterministic tie breaking."""

from .types import ScoredChunk


def reciprocal_rank_fusion(bm25_hits, dense_hits, rrf_k=60,
                          bm25_weight=1.0, dense_weight=1.0, top_n=30) -> list[ScoredChunk]:
    if rrf_k < 0 or bm25_weight < 0 or dense_weight < 0:
        raise ValueError("RRF constant and weights must be nonnegative")
    merged = {}
    for hits, source, weight in ((bm25_hits, "bm25", bm25_weight), (dense_hits, "dense", dense_weight)):
        seen = set()
        for position, hit in enumerate(hits, 1):
            if hit.chunk_id in seen:
                continue
            seen.add(hit.chunk_id)
            if hit.chunk_id not in merged:
                merged[hit.chunk_id] = hit.model_copy(deep=True, update={"rrf_score": 0.0})
            result = merged[hit.chunk_id]
            rank = getattr(hit, f"{source}_rank") or position
            if rank < 1:
                raise ValueError("Ranks are one-based")
            setattr(result, f"{source}_rank", rank)
            setattr(result, f"{source}_score", getattr(hit, f"{source}_score"))
            result.rrf_score += weight / (rrf_k + rank)
            result.final_score = result.rrf_score
    return sorted(merged.values(), key=lambda hit: (-hit.final_score, hit.chunk_id))[:max(0, top_n)]
