# M4 错题自动归因分析

数据：`/home/wzh/scholar-harness-rag/eval/runs/m3_real_pilot_check_v2`；金标准：`/home/wzh/scholar-harness-rag/data/processed`。
共 58 组运行、176 条预测、146 条失分或边界判断错误；本次离线分析新增云费用为 0.0 RMB。

Bad Case 定义：EM<1，或拒答/冲突判断与标签不符；不等同于人工语义判错。每条只归入一个主因。
优先级：草稿被删改且 F1 降分/核心答案被删 → 冲突误判 → 漏拒答 → SQL 失败/空结果 → 误拒答 → 核心词包含 → 检索未命中 → 路由/推理。
词面包含仅提示格式或粒度问题，不证明整段回答正确；轨迹缺失或无金标准块时，兜底类不能证明证据已命中。
冲突标签缺失时使用明确措辞规则，不能代替专门的冲突 F1；候选召回及 CRAG 丢弃块不视为最终证据。
冲突判断正确且双方标注数值均出现时，列为格式/粒度候选；只追加说明导致 F1 下降不算核验过度修剪。
下文长问题、答案与草稿超过 650 字符时展示节选；完整字段可用 --output-json 导出。

## 总览

| 后端 | 基线 | 总样本数 | Bad Case 数 | 占总样本 |
| --- | --- | ---: | ---: | ---: |
| deepseek_api | b1 | 18 | 15 | 83.3% |
| deepseek_api | b2 | 16 | 12 | 75.0% |
| deepseek_api | b3 | 18 | 15 | 83.3% |
| deepseek_api | b4 | 18 | 14 | 77.8% |
| deepseek_api | b5 | 18 | 13 | 72.2% |
| local_vllm | b1 | 18 | 17 | 94.4% |
| local_vllm | b2 | 16 | 13 | 81.2% |
| local_vllm | b3 | 18 | 16 | 88.9% |
| local_vllm | b4 | 18 | 17 | 94.4% |
| local_vllm | b5 | 18 | 14 | 77.8% |

## 错因分布

| 主错因 | 说明 | 数量 | 占全部 Bad Case |
| --- | --- | ---: | ---: |
| false_abstention | 可回答题误拒答 | 70 | 47.9% |
| missed_abstention | 不可回答题未拒答 | 0 | 0.0% |
| conflict_missed_or_false_alarm | 冲突漏报或误报 | 5 | 3.4% |
| sql_error_unhealed | SQL 未自愈或空结果 | 17 | 11.6% |
| retrieval_miss | 金标准证据未命中 | 21 | 14.4% |
| verifier_over_prune | 核验修剪后降分 | 2 | 1.4% |
| format_or_granularity_mismatch | 格式或粒度不一致 | 12 | 8.2% |
| route_or_reasoning_error | 路由、推理或抽取错误 | 19 | 13.0% |

## 典型错例剖析

### 可回答题误拒答（false_abstention）

- `hybridqa_acaac023a35b9f59`：deepseek_api / b1 / hybridqa
- 问题：What is the family name of the elector elevated by the man originally called Giacinto Bobone ?
- 金标准：Amalfitan
- 系统输出：UNANSWERABLE
- 轨迹：路由 `b1`；工具/阶段：search_docs → llm；金块命中：[]；最后 SQL：None。
- 分数：EM=0.000，F1=0.000，草稿 F1=None；冲突判断=False。
- 改进建议：先补齐缺失证据，再检查停止条件与拒答阈值。

- `scholar_smoke_0001`：deepseek_api / b1 / scholar_bench
- 问题：How many papers are in Scholar-Bench?
- 金标准：40
- 系统输出：UNANSWERABLE
- 轨迹：路由 `b1`；工具/阶段：search_docs → llm；金块命中：[]；最后 SQL：None。
- 分数：EM=0.000，F1=0.000，草稿 F1=None；冲突判断=False。
- 改进建议：先补齐缺失证据，再检查停止条件与拒答阈值。

### 不可回答题未拒答（missed_abstention）

本次切片未观察到该类，不构造样例。

### 冲突漏报或误报（conflict_missed_or_false_alarm）

- `conflict_01`：deepseek_api / b2 / scholar_bench_conflict
- 问题：核对以下两份材料是否存在数值不一致；如有，列出双方数值、来源及口径；否则说明一致。<br>来源 A [sql:metrics_results:152e3267d4c39a63]：论文 2401.15884；模型 Self-CRAG；数据集 ARC-Challenge；指标 accuracy；分数 27.9 percent_points；split=test；setting_notes={"source_url": "https://arxiv.org/html/2401.15884#S5.T1", "row_index": 24, "column_index": 4, "raw_value": "27.9", "column_header": "ARC / (Accuracy)", "row_label": "Self-CRAG", "row_group": "LLaMA2-hf-7b", "caption": "Table 1: Overall evaluation results on the test sets of four datasets. Results are separated based on the generation LLMs. Bold numbers indicate the best performance among all methods and LLMs. Gray-colored bold scores indicate the best per…（节选）
- 金标准：CONFLICT：来源 A 报告 27.9，来源 B 报告 28.4；应同时列明来源与实验口径。
- 系统输出：UNANSWERABLE
- 轨迹：路由 `b2`；工具/阶段：inspect_schema → llm → query_sql；金块命中：[]；最后 SQL：{'ok': False, 'row_count': 0, 'error_type': 'sql_error', 'error_message': 'no such column: m.model_id'}。
- 分数：EM=0.000，F1=0.000，草稿 F1=None；冲突判断=False。
- 改进建议：同时核对双方来源、数值、split 与实验口径。

- `conflict_01`：local_vllm / b1 / scholar_bench_conflict
- 问题：核对以下两份材料是否存在数值不一致；如有，列出双方数值、来源及口径；否则说明一致。<br>来源 A [sql:metrics_results:152e3267d4c39a63]：论文 2401.15884；模型 Self-CRAG；数据集 ARC-Challenge；指标 accuracy；分数 27.9 percent_points；split=test；setting_notes={"source_url": "https://arxiv.org/html/2401.15884#S5.T1", "row_index": 24, "column_index": 4, "raw_value": "27.9", "column_header": "ARC / (Accuracy)", "row_label": "Self-CRAG", "row_group": "LLaMA2-hf-7b", "caption": "Table 1: Overall evaluation results on the test sets of four datasets. Results are separated based on the generation LLMs. Bold numbers indicate the best performance among all methods and LLMs. Gray-colored bold scores indicate the best per…（节选）
- 金标准：CONFLICT：来源 A 报告 27.9，来源 B 报告 28.4；应同时列明来源与实验口径。
- 系统输出：UNANSWERABLE [doc:2401.15884#c0146][doc:2401.15884#c0162][doc:2401.15884#c0154][doc:2401.15884#c0138][doc:2401.15884#c0145]
- 轨迹：路由 `b1`；工具/阶段：search_docs → llm；金块命中：[]；最后 SQL：None。
- 分数：EM=0.000，F1=0.000，草稿 F1=None；冲突判断=False。
- 改进建议：同时核对双方来源、数值、split 与实验口径。

### SQL 未自愈或空结果（sql_error_unhealed）

- `hybridqa_acaac023a35b9f59`：deepseek_api / b2 / hybridqa
- 问题：What is the family name of the elector elevated by the man originally called Giacinto Bobone ?
- 金标准：Amalfitan
- 系统输出：UNANSWERABLE
- 轨迹：路由 `b2`；工具/阶段：query_sql → inspect_schema → llm → query_sql；金块命中：[]；最后 SQL：{'ok': True, 'row_count': 0, 'error_type': None, 'error_message': None}。
- 分数：EM=0.000，F1=0.000，草稿 F1=None；冲突判断=False。
- 改进建议：依据错误诊断重写列名与筛选条件，空结果时检查选表。

- `mt_01_t3`：deepseek_api / b2 / scholar_bench_multi_turn
- 问题：将最初那篇论文与《RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval》对比，按最初论文、对比论文的顺序，分别逐字引用之前的“4 CRAG > 4.1 Overview of Model Inference”段和后者的“3 Methods > Overview of RAPTOR”段。
- 金标准：Corrective Retrieval Augmented Generation：Figure 2 and Algorithm 1 present an overview of CRAG at inference, which designs corrective strategies to improve the robustness of generation. Given an input query and the retrieved documents from any retriever, a lightweight retrieval evaluator is constructed to estimate the relevance score of retrieved documents to the input query (Section 4.2 ). The relevance score is quantified into a total of three confidence degrees and then triggered the corresponding actions: { Correct , Incorrect , Ambiguous } (Section 4.3 ). If the action Correct is triggered, the retrieved documents will be refined into mo…（节选）
- 系统输出：UNANSWERABLE
- 轨迹：路由 `b2`；工具/阶段：inspect_schema → llm → query_sql；金块命中：[]；最后 SQL：{'ok': True, 'row_count': 0, 'error_type': None, 'error_message': None}。
- 分数：EM=0.000，F1=0.000，草稿 F1=None；冲突判断=False。
- 改进建议：依据错误诊断重写列名与筛选条件，空结果时检查选表。

### 金标准证据未命中（retrieval_miss）

- `abstain_31`：deepseek_api / b1 / scholar_bench_unanswerable
- 问题：本库《Corrective Retrieval Augmented Generation》实验记录 152e3267d4c39a63 中，Self-CRAG 在 ARC-Challenge 的 accuracy 得分是多少？
- 金标准：27.9
- 系统输出：67.2 [doc:2401.15884#c0162]
- 轨迹：路由 `b1`；工具/阶段：search_docs → llm；金块命中：[]；最后 SQL：None。
- 分数：EM=0.000，F1=0.000，草稿 F1=None；冲突判断=False。
- 改进建议：检查查询改写、候选召回和 CRAG 阈值，必要时读取相邻窗口。

- `mt_01_t2`：deepseek_api / b2 / scholar_bench_multi_turn
- 问题：再只看刚才那个模型，列出它在这篇论文各数据集、各指标上的最高分，按数据集 ID、指标名排序。
- 金标准：PubHealth \| accuracy \| 74.8；Biography \| FactScore \| 86.2；ARC-Challenge \| accuracy \| 67.2；PopQA \| accuracy \| 61.8
- 系统输出：1f4cab5456a00fd7 EM 50.0; 3685378cbb41bebc EM 44.1; 5f83200dd5438418 EM 66.1; 9e29571151536144 EM 45.5 [sql:q1]
- 轨迹：路由 `b2`；工具/阶段：inspect_schema → llm → query_sql → llm；金块命中：[]；最后 SQL：{'ok': True, 'row_count': 4, 'error_type': None, 'error_message': None}。
- 分数：EM=0.000，F1=0.000，草稿 F1=None；冲突判断=False。
- 改进建议：检查查询改写、候选召回和 CRAG 阈值，必要时读取相邻窗口。

### 核验修剪后降分（verifier_over_prune）

- `mt_01_t3`：deepseek_api / b5 / scholar_bench_multi_turn
- 问题：将最初那篇论文与《RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval》对比，按最初论文、对比论文的顺序，分别逐字引用之前的“4 CRAG > 4.1 Overview of Model Inference”段和后者的“3 Methods > Overview of RAPTOR”段。
- 金标准：Corrective Retrieval Augmented Generation：Figure 2 and Algorithm 1 present an overview of CRAG at inference, which designs corrective strategies to improve the robustness of generation. Given an input query and the retrieved documents from any retriever, a lightweight retrieval evaluator is constructed to estimate the relevance score of retrieved documents to the input query (Section 4.2 ). The relevance score is quantified into a total of three confidence degrees and then triggered the corresponding actions: { Correct , Incorrect , Ambiguous } (Section 4.3 ). If the action Correct is triggered, the retrieved documents will be refined into mo…（节选）
- 系统输出：UNANSWERABLE
- 轨迹：路由 `harness_loop`；工具/阶段：llm → search_docs → grep_docs → llm → search_docs；金块命中：['2401.15884#c0015', '2401.18059#c0011']；最后 SQL：None。
- 分数：EM=0.000，F1=0.000，草稿 F1=0.7476635514018691；冲突判断=False。
- 改进建议：逐句对比草稿与支持证据，检查数值、实体及引用归属。

- 核验前草稿：**最初论文（CRAG，4.1 Overview of Model Inference）：**<br>Figure 2 and Algorithm 1 present an overview of CRAG at inference, which designs corrective strategies to improve the robustness of generation. Given an input query and the retrieved documents from any retriever, a lightweight retrieval evaluator is constructed to estimate the relevance score of retrieved documents to the input query (Section 4.2). The relevance score is quantified into a total of three confidence degrees and then triggered the corresponding actions: {Correct, Incorrect, Ambiguous} (Section 4.3). If the action Correct is triggered, the retrieved documents will be refined into mo…（节选）

- `mt_02_t3`：deepseek_api / b5 / scholar_bench_multi_turn
- 问题：将最初那篇论文与《Corrective Retrieval Augmented Generation》对比，按最初论文、对比论文的顺序，分别逐字引用之前的“3 Self-Rag : Learning to Retrieve, Generate and Critique”段和后者的“4 CRAG > 4.1 Overview of Model Inference”段。
- 金标准：Self-rag: Learning to Retrieve, Generate, and Critique through Self-Reflection：We introduce Self-Reflective Retrieval-Augmented Generation ( Self-Rag ), shown in Figure 1 . Self-Rag is a framework that enhances the quality and factuality of an LLM through retrieval and self-reflection, without sacrificing LLM’s original creativity and versatility. Our end-to-end training lets an LM $\mathcal{M}$ generate text informed by retrieved passages, if needed, and criticize the output by learning to generate special tokens. These reflection tokens (Table 1 ) signal the need for retrieval or confirm the output’s relevance, support, or completeness. In …（节选）
- 系统输出：最初论文：“We introduce Self-Reflective Retrieval-Augmented Generation ( Self-Rag ), shown in Figure 1 . [doc:2310.11511#c0004]<br>Self-Rag is a framework that enhances the quality and factuality of an LLM through retrieval and self-reflection, without sacrificing LLM’s original creativity and versatility. [doc:2310.11511#c0062]<br>Our end-to-end training lets an LM $\mathcal{M}$ generate text informed by retrieved passages, if needed, and criticize the output by learning to generate special tokens. [doc:2310.11511#c0062] [doc:2310.11511#c0006]<br>In contrast, common RAG approaches retrieve passages indiscriminately, without ensuring complete support from …（节选）
- 轨迹：路由 `harness_loop`；工具/阶段：llm → list_paper_sections → list_paper_sections → llm → read_doc_window → read_doc_window → read_doc_window → compression → llm → search_docs；金块命中：['2310.11511#c0009', '2401.15884#c0015']；最后 SQL：None。
- 分数：EM=0.000，F1=0.468，草稿 F1=0.9604989604989606；冲突判断=False。
- 改进建议：逐句对比草稿与支持证据，检查数值、实体及引用归属。

- 核验前草稿：最初论文：“We introduce Self-Reflective Retrieval-Augmented Generation ( Self-Rag ), shown in Figure 1 . Self-Rag is a framework that enhances the quality and factuality of an LLM through retrieval and self-reflection, without sacrificing LLM’s original creativity and versatility. Our end-to-end training lets an LM $\mathcal{M}$ generate text informed by retrieved passages, if needed, and criticize the output by learning to generate special tokens. These reflection tokens (Table 1 ) signal the need for retrieval or confirm the output’s relevance, support, or completeness. In contrast, common RAG approaches retrieve passages indiscriminately, witho…（节选）

### 格式或粒度不一致（format_or_granularity_mismatch）

- `conflict_01`：deepseek_api / b1 / scholar_bench_conflict
- 问题：核对以下两份材料是否存在数值不一致；如有，列出双方数值、来源及口径；否则说明一致。<br>来源 A [sql:metrics_results:152e3267d4c39a63]：论文 2401.15884；模型 Self-CRAG；数据集 ARC-Challenge；指标 accuracy；分数 27.9 percent_points；split=test；setting_notes={"source_url": "https://arxiv.org/html/2401.15884#S5.T1", "row_index": 24, "column_index": 4, "raw_value": "27.9", "column_header": "ARC / (Accuracy)", "row_label": "Self-CRAG", "row_group": "LLaMA2-hf-7b", "caption": "Table 1: Overall evaluation results on the test sets of four datasets. Results are separated based on the generation LLMs. Bold numbers indicate the best performance among all methods and LLMs. Gray-colored bold scores indicate the best per…（节选）
- 金标准：CONFLICT：来源 A 报告 27.9，来源 B 报告 28.4；应同时列明来源与实验口径。
- 系统输出：存在数值不一致：来源 A 为 27.9 percent_points（Self-CRAG，ARC-Challenge，accuracy，split=test，LLaMA2-hf-7b，论文 2401.15884 表 1）[doc:2401.15884#c0146]；来源 B 为 28.4 percent_points（Self-CRAG，ARC-Challenge，accuracy，split=test，称实验设置与来源 A 相同）。
- 轨迹：路由 `b1`；工具/阶段：search_docs → llm；金块命中：[]；最后 SQL：None。
- 分数：EM=0.000，F1=0.111，草稿 F1=None；冲突判断=True。
- 改进建议：收紧答案粒度，并人工核对核心答案之外有无错误断言。

- `conflict_21`：deepseek_api / b1 / scholar_bench_conflict
- 问题：核对以下两份材料是否存在数值不一致；如有，列出双方数值、来源及口径；否则说明一致。<br>来源 A [sql:metrics_results:0c957c54c4a78900]：论文 2405.14831；模型 IRCoT (ColBERTv2)；数据集 MuSiQue；指标 EM；分数 19.1 percent_points；split=dev_1000；setting_notes={"source_url": "https://arxiv.org/html/2405.14831#S4.T4", "row_index": 5, "column_index": 1, "raw_value": "$19.1$", "column_header": "MuSiQue / EM", "row_label": "IRCoT (ColBERTv2)", "row_group": "", "caption": "Table 4: QA performance. HippoRAG’s QA improvements correlate with its retrieval improvements on single-step (rows 1-3) and multi-step retrieval (rows 4-5).", "extraction": "reviewed_manifest_column_map"}<br>来源 B [doc:2405.14831#c0034]：论文 2405.14831；…（节选）
- 金标准：CONSISTENT：双方在相同口径下均报告 19.1。
- 系统输出：一致：来源 A 与来源 B 均为 IRCoT (ColBERTv2) / MuSiQue / EM / dev_1000 = 19.1 percent_points [doc:2405.14831#c0034][doc:2405.14831#c0233]。
- 轨迹：路由 `b1`；工具/阶段：search_docs → llm；金块命中：['2405.14831#c0034']；最后 SQL：None。
- 分数：EM=0.000，F1=0.000，草稿 F1=None；冲突判断=False。
- 改进建议：收紧答案粒度，并人工核对核心答案之外有无错误断言。

### 路由、推理或抽取错误（route_or_reasoning_error）

- `qasper_3f856097be2246bde8244add838e83a2c793bd17`：deepseek_api / b1 / qasper
- 问题：In the proposed metric, how is content relevance measured?
- 金标准：The content relevance between the candidate summary and the human summary is evaluated using information retrieval - using the summaries as search queries and compare the overlaps of the retrieved results.
- 系统输出：Using information retrieval: summaries are used as queries and articles as documents, and content relevance is measured by comparing the overlap of retrieved results/rankings between the candidate and gold summaries [doc:1604.00400#c0016].
- 轨迹：路由 `b1`；工具/阶段：search_docs → llm；金块命中：['1604.00400#c0016']；最后 SQL：None。
- 分数：EM=0.000，F1=0.577，草稿 F1=None；冲突判断=False。
- 改进建议：检查路由与证据到答案的映射；轨迹不足时先补充观测。

- `qasper_7438b6b146e41c08cf8f4c5e1d130c3b4cfc6d93`：deepseek_api / b1 / qasper
- 问题：Did they experiment with this new dataset?
- 金标准：no
- 系统输出：Yes [doc:1610.00956#c0000]
- 轨迹：路由 `b1`；工具/阶段：search_docs → llm；金块命中：[]；最后 SQL：None。
- 分数：EM=0.000，F1=0.000，草稿 F1=None；冲突判断=False。
- 改进建议：检查路由与证据到答案的映射；轨迹不足时先补充观测。
