# M2：B3 与 B4 零云费用冒烟对比

生成时间：2026-12-07T20:28:39.005918+00:00。

## 实验边界

生成后端：`provider=mock`，模型标识 `mock`；8000 端口探测：不可用。
本报告为离线流程与架构对照验证，0.0 RMB。规则生成结果不代表真实语言模型能力，也不作为正式优劣结论。
真实检索：`NVIDIA GeForce RTX 4090`，BGE-M3 + FTS5/BM25 + RRF + BGE-Reranker-v2-m3 + CRAG。
B3 使用拍平表格与正文的 flattened_chunks；B4 使用正文 chunks 和只读 scholar_bench.sqlite。所有 SQL 行来自真实 SQLite 执行。
B3 的召回与精排实际运行在 GPU；B4 在 20 题中按 SQL/目录/窗口取证，不强制 GPU 检索，额外跨论文案例中的 search_docs 才实际执行 GPU 检索与精排。因此 B4 的低延迟包含规则直接定位章节的收益。
同一确定性响应器处理两系统；只接收自然语言问题及可见证据，不接收 qid、金答案或 gold SQL。统计 SQL 模板和章节直查规则专为开发样本流程验证，不能外推到任意问题。
跨源题注入一次不存在的 metric_score 列，再根据真实 SQLite 错误的 Schema 改为 metric_value；自愈率是受控故障注入结果。
模型及索引加载后各预热一次；延迟包含规则/本地生成、检索、SQL、Harness 和缓存访问，不含模型加载。

两系统使用相同生成后端；B4 工具步数上限 12，单题保守 Token 预算 200000，压缩水位 1000000。本组不主动触发压缩，压缩一致性由独立集成测试验证。

## 开发集 20 题结果

| 指标 | B3 固定 7 阶段串行流水线 | B4 动态多源 Harness |
| --- | ---: | ---: |
| EM | 0.1500 | 0.9500 |
| Token F1 | 0.2438 | 0.9786 |
| Recall@5 | 0.6250 | 1.0000 |
| SQL 执行成功率 | N/A | 1.0000 |
| SQL 自愈率 | N/A | 1.0000 |
| 平均工具步数 | 1.4000 | 3.0000 |
| P50 延迟（秒） | 0.0818 | 0.0076 |
| P95 延迟（秒） | 0.2793 | 0.0182 |
| 云费用（元） | 0.0000 | 0.0000 |

样本组成：12 道 SQL、4 道单篇方法直查、4 道跨表与正文联合题。下表按题型独立评分：

| 题型 | 题数 | B3 EM / F1 | B4 EM / F1 |
| --- | ---: | ---: | ---: |
| SQL 统计 | 12 | 0.0000 / 0.0232 | 0.9167 / 0.9643 |
| 单篇方法直查 | 4 | 0.7500 / 0.7951 | 1.0000 / 1.0000 |
| 跨表与正文联合 | 4 | 0.0000 / 0.3542 | 1.0000 / 1.0000 |

B3 未调用结构化 SQL，SQL 指标为 N/A。B4 SQL 执行分母为实际调用 SQL 的题，自愈分母为 SQL 错误事件；平均步数按主代理工具调用统计，子代理调用详见子轨迹。
本次 B4 有 20 道 SQL 适用题，4 次 SQL 错误、4 次自愈。方法直查也通过 SQL 确定论文 ID，所以计入 SQL 适用题。
Recall@5 仅统计含 gold_chunk_ids 的 8 题，使用实际暴露的完整块 ID；引用 ID 不参与 EM/F1。第 10 题 gold_answers 为三个独立结果行，现有评分器按备选答案取最高分；完整返回三行会被扣分，此限制同时适用于两系统。

## Trace 观测案例

- B3 额外跨论文案例：`guardrails → nlu_rewrite → search_docs → rerank → search_docs → reflect → generate → memory`。
  回答节选：UNANSWERABLE
- B4 额外跨论文案例：`inspect_schema → query_sql → explore_papers`。
  回答节选：2310.11511 | Self-rag: Learning to Retrieve, Generate, and Critique through Self-Reflection | 142 ; 2405.14831 | HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models | 120 [sql:q1] ; We introduce Self-Reflective Retrieval-Augmented Generation ( Self-Rag ), shown in Figure 1 . Self-Rag is a framework that enhances the quality and factuality of an LLM through retrieval and self-reflection, without sacrificing LLM’s origin
  子代理 2310.11511：`search_docs → list_paper_sections → read_doc_window`；证据 `doc:2310.11511#c0009`。
  子代理 2405.14831：`search_docs`；证据 `doc:2405.14831#c0008`。

B4 额外案例先对 papers 与 metrics_results 聚合选出两篇论文，再并发 explore_papers。子代理只访问各自论文，主消息只保留 findings/citations；完整正文与子步骤保存在 subagent_traces。
压缩、重复调用熔断和 JSONL/CLI 往返另由 tests/test_m2_integration.py 验证；不把单测中的强制触发当作自然模型表现。

SQL 自愈观测可在 `b4/traces.jsonl` 的跨源题中复查：`inspect_schema → query_sql（metric_score 报错）→ query_sql（Schema 确认 metric_value 后重写成功）→ list_paper_sections → read_doc_window`，成功 SQL 引用为 `[sql:q2]`，文档引用保留完整 `[doc:paper_id#chunk_id]`。

## 复现与原始证据

```bash
bash scripts/bootstrap_venv.sh
.venv/bin/pip install -e '.[dev,retrieval,data,server]'
.venv/bin/python -m eval.benchmark_m2_smoke --provider mock --data-dir /home/wzh/scholar-harness-rag/data/processed --output-dir eval/runs/m2_smoke
.venv/bin/pytest -v
```

原始 predictions.jsonl、Turn/Step traces.jsonl、summary.json、run.json 与本地请求缓存保存在 `eval/runs/m2_smoke`。数据、索引、缓存和运行轨迹均不提交 Git；重新计时请使用新输出目录，原目录用于断点续跑。

| 数据文件 | SHA256 |
| --- | --- |
| dev_smoke_20.jsonl | `f40fe18ba58e8c8b857b0f1f01942ba370d968e1c79a6c2562473b3bff007635` |
| chunks.jsonl | `391200a50434f3840ef832a18ab685848f02e46f998344c4d6b85705fe514633` |
| flattened_chunks.jsonl | `e03b7718f28b1e58ab02974388bba861bf05b92b3bf94ac673a5f26ae7e9c5ce` |
| scholar_bench.sqlite | `3f7d54cf6e6d45a25b64f0329cfa174416663d5723310ee6fb83d4ca133930f4` |
