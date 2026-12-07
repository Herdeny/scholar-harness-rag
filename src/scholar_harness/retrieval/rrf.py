"""加权倒数排名融合（RRF）：只比较名次，避免直接相加不同尺度的检索分数。"""

from .types import ScoredChunk


def reciprocal_rank_fusion(bm25_hits, dense_hits, rrf_k=60,
                          bm25_weight=1.0, dense_weight=1.0, top_n=30) -> list[ScoredChunk]:
    """按 chunk_id 合并两路结果，累加 weight / (rrf_k + rank)，再截取 Top-N。

    同一路重复块只计一次；跨路重复块保留双方分数，分数相同按块 ID 稳定排序。"""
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
            setattr(result, f"{source}_rank", rank)
            setattr(result, f"{source}_score", getattr(hit, f"{source}_score"))
            # rrf_k 平滑头部名次差；同一块在两路都靠前时，贡献会叠加。
            result.rrf_score += weight / (rrf_k + rank)
            result.final_score = result.rrf_score
    return sorted(merged.values(), key=lambda hit: (-hit.final_score, hit.chunk_id))[:top_n]
