"""Self-RAG 输出核验：引用、事实支持、跨源冲突和校准拒答。"""

from .citation_verifier import (
    ConflictItem,
    SelfRAGVerifier,
    SentenceCheck,
    VerificationReport,
    build_observed_evidence,
    extract_citations,
    split_sentences,
)

__all__ = [
    "ConflictItem",
    "SelfRAGVerifier",
    "SentenceCheck",
    "VerificationReport",
    "build_observed_evidence",
    "extract_citations",
    "split_sentences",
]
