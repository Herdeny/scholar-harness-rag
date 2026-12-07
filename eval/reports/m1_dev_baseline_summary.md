# 里程碑 1：开发集基线与检索结果

测量时间：2026-12-07T18:33:39.999254+00:00；设备：NVIDIA GeForce RTX 4090。云端总费用：**0.0 RMB**。

## 真实 GPU 检索消融

检索链为 BAAI/bge-m3（fp16，max_length=1024）+ SQLite FTS5/BM25 + RRF + BAAI/bge-reranker-v2-m3（fp16，max_length=1024），运行于 cuda:0。Top-K=5，candidate_k=25；所有模式均关闭 CRAG，以单独比较排序效果。语料为 chunks.jsonl。每种模式先预热一次，计时不含索引和模型加载。检索时不使用金标准论文或表格范围过滤；排除没有金标准块或 retrieval_eligible=false 的题目。块召回率取各题金标准证据覆盖比例的均值；文档召回率使用前五个命中块的论文 ID 计算。

| 数据集 | 检索模式 | 适用题数 | 块召回率@5 | 文档召回率@5 | P50（毫秒） | P95（毫秒） |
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

## 端到端离线流程验证

**provider=mock（离线流程验证，0.0 RMB）。** mock 按确定规则选择文本片段或根据表结构生成 SELECT，这些分数用于验证流程，不能代表真实模型的问答质量。mock 不接收金标准答案、金标准 SQL、题目 ID 或金标准表 ID。B1 在 flattened_chunks.jsonl 上执行真实的纯稠密 Top-5 检索；B2 执行真实的只读 SQLite 查询，按词法匹配自动选表（HybridQA 取五张候选表），每题严格只尝试一次 SQL。生成统一经过 UnifiedLLMClient，保留磁盘缓存和费用统计。mock Token 数由客户端按字节保守估算，没有使用模型分词器。QASPER 没有 SQLite 数据库，因此 B2 不适用（N/A）。延迟包含检索或选表、SQL、生成或缓存读取及轨迹构建，不含索引加载。可通过 --provider 切换为真实 vLLM 或 DeepSeek 评测。

| 数据集 | 系统 | 题数 | EM | Token F1 | 块召回率@5 | 文档召回率@5 | SQL 执行成功率 | 拒答 F1 / 准确率 | P50（秒） | P95（秒） | 平均输入 / 输出 Token | 费用（元） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hybridqa | b1 | 50 | 0.0000 | 0.0258 | 0.3237 | 0.3237 | N/A | 0.0000 / 1.0000 | 0.0152 | 0.0163 | 8116.1600 / 1357.9800 | 0.0 |
| hybridqa | b2 | 50 | 0.0000 | 0.0005 | N/A | N/A | 1.0000 | 0.0000 / 1.0000 | 0.0122 | 0.0133 | 20519.2200 / 2596.3200 | 0.0 |
| qasper | b1 | 30 | 0.0000 | 0.0609 | 0.1667 | 0.4074 | N/A | 0.0000 / 0.9333 | 0.0138 | 0.0155 | 5099.5333 / 1327.3667 | 0.0 |
| scholar_bench | b1 | 20 | 0.0000 | 0.0775 | 0.5000 | 1.0000 | N/A | 0.0000 / 1.0000 | 0.0125 | 0.0131 | 5848.1500 / 1537.5500 | 0.0 |
| scholar_bench | b2 | 20 | 0.1000 | 0.1368 | N/A | N/A | 1.0000 | 0.0000 / 1.0000 | 0.0085 | 0.0088 | 21014.9000 / 3238.0000 | 0.0 |

## 复现命令与产物

```sh
bash scripts/bootstrap_venv.sh
.venv/bin/python -m eval.benchmark_m1 --data-dir /home/wzh/scholar-harness-rag/data/processed --output-dir eval/runs/m1_dev
.venv/bin/pytest -v
```

重复运行时从 predictions.jsonl 续跑，保留已记录的 Token 与费用；重新测时请使用新输出目录。retrieval.jsonl 保存增量检索轨迹；benchmark.json 保存源文件 SHA256 与索引构建/加载耗时。每个基线目录包含 run.json、predictions.jsonl、traces.jsonl、summary.json 和 summary.md。运行产物、语料和索引均由 Git 忽略。消融续跑要求数据和模型保持一致，变更后请使用新目录。

## 验收记录与结论

原始评测的验收记录：`.venv/bin/pytest -v` **191 项通过**，无失败、无跳过（6.58 秒；有七条既有的多进程 fork 弃用警告）。其中包含 48 项新增的基线、指标和检查点测试，以及真实 CUDA BGE 检索冒烟测试。跨进程缓存测试曾暴露 WAL 并发初始化竞争；初始化现已使用文件锁，该测试连续通过五次后，完整测试集通过。此段保留原始验收数据；当前代码的测试结果以新提交的验证记录为准。

以上是小规模开发集结果。HybridQA 精排后的块召回率@5 为 0.4852，纯稠密检索为 0.3275；QASPER 对应为 0.2731 和 0.1667。B2 在 50 道 HybridQA 与 20 道 Scholar-Bench 冒烟题上均成功执行 SQL，这说明语句可执行，不能据此认定答案语义正确。本次原始评测使用 mock 生成，云端费用为零，尚未测量真实生成模型的问答质量和云端实际计费。
