"""用微型真实 SQLite/FAISS 语料跑完 29 个格子，再验证整张试跑矩阵断点复用。"""

import json
import sqlite3

import numpy as np

from eval.real_pilot_support import SLICES
from eval.run_real_pilot import main
from scholar_harness.config import ScholarConfig
from scholar_harness.contracts import EvalQuestion


class OfflineEncoder:
    """只有向量计算使用替身，索引、SQL、Harness、缓存和检查点仍执行真实实现。"""
    cache_key = "pilot-offline-test-v1"
    calls = 0

    def encode(self, texts):
        self.calls += 1
        return np.ones((len(texts), 8), dtype=np.float32)


class OfflineReranker:
    """固定高相关分数便于验证编排，不把结果当作真实 BGE 检索效果。"""
    calls = 0

    def score(self, query, texts):
        self.calls += 1
        return [0.9] * len(texts)


def test_all_29_mock_cells_resume_without_new_retrieval_or_generation(tmp_path, monkeypatch, capsys):
    """报告中每条基线都对应实际检查点；第二次运行不得执行任何新模型调用。"""
    for dataset in ["hybridqa", "qasper", "scholar_bench"]:
        directory = tmp_path / dataset
        directory.mkdir()
        chunk = {"chunk_id": "p#c1", "paper_id": "p", "title": "Paper", "section_path": "Method",
                 "section_type": "method", "chunk_index": 0, "text": "There is one paper."}
        for filename in ["chunks.jsonl", "flattened_chunks.jsonl"]:
            (directory / filename).write_text(json.dumps(chunk) + "\n")
        if dataset != "qasper":
            with sqlite3.connect(directory / f"{dataset}.sqlite") as conn:
                conn.execute("CREATE TABLE papers(paper_id TEXT,title TEXT)")
                conn.execute("INSERT INTO papers VALUES ('p','Paper')")
    for dataset, (split, _) in SLICES.items():
        boundary = dataset.startswith("scholar_bench_")
        directory = tmp_path / ("scholar_bench/boundary" if boundary else dataset)
        directory.mkdir(exist_ok=True)
        questions = [EvalQuestion(qid=f"{dataset}_{i}", dataset=dataset, split=split,
            question="How many papers?", gold_answers=["1"], is_unanswerable=i < 7,
            metadata={"session_id": f"session_{i // 4}", "turn_index": i % 4,
                      "has_conflict": i < 7}) for i in range(12)]
        (directory / f"{split}.jsonl").write_text("\n".join(q.model_dump_json() for q in questions) + "\n")
    config = ScholarConfig()
    config.llm.cache_path = str(tmp_path / "responses.sqlite3")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(config.model_dump_json())
    args = ["--providers", "mock", "--parallel", "--limit", "2", "--data-dir", str(tmp_path),
            "--config", str(config_path), "--output-dir", str(tmp_path / "runs"),
            "--report", str(tmp_path / "report.md"), "--retrieval-device", "cpu"]
    encoder, reranker = OfflineEncoder(), OfflineReranker()
    first = main(args, encoder=encoder, reranker=reranker)
    progress = capsys.readouterr().out
    assert "[mock | b1 | hybridqa 1/2] qid=" in progress
    assert "耗时=" in progress and "累计费用=0.000000 RMB" in progress
    assert "切换基线" in progress and "开始数据集" in progress and "全部评测完成" in progress
    assert f"报告={tmp_path / 'report.md'}" in progress
    assert len(list((tmp_path / "runs").glob("mock/*/*/run.json"))) == 29
    assert all(summary["total_cost_rmb"] == 0 for datasets in first["mock"].values()
               for summary in datasets.values())
    assert first["mock"]["b5"]["scholar_bench_multi_turn"]["n"] == 8
    counts = encoder.calls, reranker.calls

    def fail(*args, **kwargs):
        raise AssertionError("续跑不应产生新的模型生成")
    monkeypatch.setattr("scholar_harness.llm.UnifiedLLMClient._mock", fail)
    assert main(args, encoder=encoder, reranker=reranker) == first
    assert (encoder.calls, reranker.calls) == counts
