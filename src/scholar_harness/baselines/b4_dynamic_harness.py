"""B4：所有问题直接进入动态多源探索循环，不启用入口复杂度路由。"""

from pathlib import Path

from scholar_harness.db import ReadOnlySQLiteRunner
from scholar_harness.harness import DynamicHarnessRunner
from scholar_harness.retrieval import (
    BGEM3Encoder,
    BGEReranker,
    CRAGRelevanceFilter,
    HybridRetrievalService,
)
from scholar_harness.tools import MultiSourceToolbox


class B4DynamicHarnessRAG(DynamicHarnessRunner):
    """复用真实工具箱和 Harness；predict/run 与统一评测契约保持一致。"""

    @classmethod
    def from_data(cls, data_dir, client, *, encoder=None, reranker=None,
                  dataset=None, **runner_options):
        """读取正文和可选 SQLite；QASPER 没有数据库，只公布文档工具。"""
        directory = Path(data_dir)
        config = client.config
        retrieval = HybridRetrievalService(
            encoder=encoder or BGEM3Encoder(config.retrieval.embedding_model,
                device=config.retrieval.embedding_device),
            reranker=reranker or BGEReranker(config.retrieval.rerank_model,
                device=config.retrieval.rerank_device),
            crag_filter=CRAGRelevanceFilter(config.retrieval.crag_high_threshold,
                                          config.retrieval.crag_low_threshold),
        ).build_or_load(directory / "chunks.jsonl", directory / "index_chunks")
        dataset = dataset or directory.name
        database = directory / f"{dataset}.sqlite"
        sql_runner = ReadOnlySQLiteRunner(database, max_rows=config.harness.sql_max_rows,
            timeout_sec=config.harness.sql_timeout_sec) if database.exists() else None
        options = dict(max_tool_steps=config.harness.max_tool_steps,
            max_question_tokens=config.harness.max_question_tokens,
            compression_threshold_tokens=config.harness.compression_threshold_tokens,
            keep_recent_observations=config.harness.recent_observation_turns,
            repeat_limit=config.harness.loop_repeat_limit,
            max_workers=config.harness.max_subagents)
        options.update(runner_options)
        return cls(client, MultiSourceToolbox(retrieval, sql_runner, dataset=dataset), **options)
