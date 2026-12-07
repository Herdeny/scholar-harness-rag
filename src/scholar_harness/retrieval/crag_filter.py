"""Calibrated relevance grades and explicit retrieval failure signals."""

import math

from .types import FilteredChunkInfo, ScoredChunk

REWRITE_HINT = ("Broaden the query keywords, try grep_docs for exact terms or formulas, "
                "or remove restrictive paper/section filters before searching again.")


class CRAGRelevanceFilter:
    def __init__(self, high_threshold=0.55, low_threshold=0.15, enabled=True):
        if not 0 <= low_threshold <= high_threshold <= 1:
            raise ValueError("CRAG thresholds must satisfy 0 <= low <= high <= 1")
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        self.enabled = enabled

    def apply(self, hits: list[ScoredChunk], *, enabled: bool | None = None):
        active = self.enabled if enabled is None else (self.enabled and enabled)
        kept, dropped = [], []
        for original in hits:
            hit = original.model_copy(deep=True)
            if active:
                score = hit.rerank_score
                if score is None or not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError("CRAG requires calibrated rerank_score probabilities")
                hit.relevance_grade = ("high" if score >= self.high_threshold else
                                       "ambiguous" if score >= self.low_threshold else "low")
                if hit.relevance_grade == "low":
                    dropped.append(FilteredChunkInfo(chunk_id=hit.chunk_id, paper_id=hit.paper_id,
                        section_path=hit.section_path, score=score, reason="below_crag_low_threshold"))
                    continue
            kept.append(hit)
        low_confidence = not kept
        return kept, dropped, low_confidence, REWRITE_HINT if low_confidence else None
