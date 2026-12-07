"""按精排分数做 CRAG 式相关性分级，剔除低相关块并明确发出检索不足信号。"""

from .types import FilteredChunkInfo, ScoredChunk

REWRITE_HINT = ("Broaden the query keywords, try grep_docs for exact terms or formulas, "
                "or remove restrictive paper/section filters before searching again.")


class CRAGRelevanceFilter:
    """高阈值以上为 high，中间为 ambiguous，低阈值以下为 low 并丢弃。"""
    def __init__(self, high_threshold=0.55, low_threshold=0.15, enabled=True):
        """保存两个分级阈值与总开关；阈值针对 sigmoid 精排分数。"""
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        self.enabled = enabled

    def apply(self, hits: list[ScoredChunk], *, enabled: bool | None = None):
        """复制候选后分级，保留 high/ambiguous；没有保留结果时返回查询改写建议。

        调用侧可以临时关闭过滤，但不能越过实例总开关重新启用；输入对象保持不变。"""
        active = self.enabled if enabled is None else (self.enabled and enabled)
        kept, dropped = [], []
        for original in hits:
            hit = original.model_copy(deep=True)
            if active:
                # 这里必须使用精排后的 0..1 分数；BM25、内积和 RRF 分数不能共用此阈值。
                score = hit.rerank_score
                hit.relevance_grade = ("high" if score >= self.high_threshold else
                                       "ambiguous" if score >= self.low_threshold else "low")
                if hit.relevance_grade == "low":
                    dropped.append(FilteredChunkInfo(chunk_id=hit.chunk_id, paper_id=hit.paper_id,
                        section_path=hit.section_path, score=score, reason="below_crag_low_threshold"))
                    continue
            kept.append(hit)
        low_confidence = not kept
        return kept, dropped, low_confidence, REWRITE_HINT if low_confidence else None
