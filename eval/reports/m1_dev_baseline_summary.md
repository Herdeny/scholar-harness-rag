# Milestone 1 dev baseline and retrieval summary

Measured 2026-12-07T18:33:39.999254+00:00 on NVIDIA GeForce RTX 4090. Total cloud spend: **0.0 RMB**.

## Real GPU retrieval ablation

BAAI/bge-m3 (fp16, max_length=1024) + SQLite FTS5/BM25 + RRF + BAAI/bge-reranker-v2-m3 (fp16, max_length=1024), cuda:0. Top-K=5, candidate_k=25; CRAG disabled in all modes to isolate ranking. Corpus: chunks.jsonl. Each mode receives one warm-up query; index/model loading is excluded. No paper/table oracle filters. Questions with no gold chunks or retrieval_eligible=false are excluded. Recall is mean fraction of gold evidence covered per question; Doc Recall counts the first five chunk hits' paper IDs.

| Dataset | Mode | Eligible N | Chunk Recall@5 | Doc Recall@5 | P50 ms | P95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| hybridqa | dense_only | 37 | 0.3275 | 0.3275 | 11.3434 | 12.1158 |
| hybridqa | bm25_only | 37 | 0.3018 | 0.3018 | 8.6791 | 11.6474 |
| hybridqa | hybrid_no_rerank | 37 | 0.2973 | 0.3243 | 22.0046 | 26.1187 |
| hybridqa | hybrid_rerank | 37 | 0.4852 | 0.4852 | 99.3646 | 135.1919 |
| qasper | dense_only | 27 | 0.1667 | 0.4074 | 9.5617 | 10.3628 |
| qasper | bm25_only | 27 | 0.1432 | 0.4074 | 3.5028 | 5.3209 |
| qasper | hybrid_no_rerank | 27 | 0.1772 | 0.5926 | 14.3703 | 16.5209 |
| qasper | hybrid_rerank | 27 | 0.2731 | 0.5926 | 67.0618 | 119.9446 |
| scholar_bench | dense_only | 8 | 0.7500 | 1.0000 | 7.8958 | 8.3279 |
| scholar_bench | bm25_only | 8 | 0.8750 | 1.0000 | 5.6463 | 6.4597 |
| scholar_bench | hybrid_no_rerank | 8 | 0.8750 | 1.0000 | 14.2425 | 15.1185 |
| scholar_bench | hybrid_rerank | 8 | 1.0000 | 1.0000 | 74.2669 | 79.6739 |

## End-to-end offline pipeline verification

**provider=mock (offline pipeline verification, 0.0 RMB).** These are deterministic span-selection/schema-aware SELECT probes, not learned-model QA quality estimates. No gold answers, gold SQL, question IDs or gold table IDs enter the mock responder. B1 executes real dense-only Top-5 retrieval over flattened_chunks.jsonl; B2 executes real read-only SQLite queries, auto lexical table selection (five HybridQA candidates), strict single-shot SQL. All generation calls use UnifiedLLMClient with disk cache and spend guard. Mock token counts use the client's conservative byte-based estimator, not a model tokenizer. QASPER B2 is N/A because QASPER has no SQLite database. Latency includes retrieval/schema selection, SQL, generation/cache and trace construction; excludes index loading. Live vLLM / DeepSeek off-peak evaluation is ready through --provider.

| Dataset | System | N | EM | Token F1 | Chunk R@5 | Doc R@5 | SQL success | Abstention F1 / accuracy | P50 s | P95 s | Avg input / output tokens | RMB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hybridqa | b1 | 50 | 0.0000 | 0.0258 | 0.3237 | 0.3237 | N/A | 0.0000 / 1.0000 | 0.0152 | 0.0163 | 8116.1600 / 1357.9800 | 0.0 |
| hybridqa | b2 | 50 | 0.0000 | 0.0005 | N/A | N/A | 1.0000 | 0.0000 / 1.0000 | 0.0122 | 0.0133 | 20519.2200 / 2596.3200 | 0.0 |
| qasper | b1 | 30 | 0.0000 | 0.0609 | 0.1667 | 0.4074 | N/A | 0.0000 / 0.9333 | 0.0138 | 0.0155 | 5099.5333 / 1327.3667 | 0.0 |
| scholar_bench | b1 | 20 | 0.0000 | 0.0775 | 0.5000 | 1.0000 | N/A | 0.0000 / 1.0000 | 0.0125 | 0.0131 | 5848.1500 / 1537.5500 | 0.0 |
| scholar_bench | b2 | 20 | 0.1000 | 0.1368 | N/A | N/A | 1.0000 | 0.0000 / 1.0000 | 0.0085 | 0.0088 | 21014.9000 / 3238.0000 | 0.0 |

## Reproduction and artifacts

```sh
bash scripts/bootstrap_venv.sh
.venv/bin/python -m eval.benchmark_m1 --data-dir /home/wzh/scholar-harness-rag/data/processed --output-dir eval/runs/m1_dev
.venv/bin/pytest -v
```

Repeated baseline runs resume from predictions.jsonl and preserve guard run accounting. Use a fresh output directory for fresh timing. Incremental retrieval traces are in retrieval.jsonl; benchmark.json records source SHA256 hashes and build/load timing. Each baseline directory contains run.json, predictions.jsonl, traces.jsonl, summary.json and summary.md. Artifacts, corpora and indexes remain gitignored. Ablation resume assumes unchanged data/models; choose a fresh directory after changing either.

## Verification

`.venv/bin/pytest -v`: **191 passed**, no failures or skips (6.58 s; seven existing multiprocessing fork deprecation warnings). This includes 48 new baseline, metric and checkpoint tests, plus the real CUDA BGE retrieval smoke test. The existing cross-process cache test exposed a concurrent WAL initialization race; cache initialization now uses an advisory file lock, and that test passed five consecutive runs before the full suite passed.

These are small development samples. HybridQA reranked Chunk Recall@5 is 0.4852 versus 0.3275 for dense-only; QASPER is 0.2731 versus 0.1667. B2 executed SQL successfully on all 50 HybridQA and 20 Scholar-Bench smoke items, which verifies execution rather than semantic correctness. Learned-model answer quality and cloud pricing are not evaluated in this zero-cost run.
