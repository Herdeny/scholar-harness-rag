# M4 错题自动归因分析

数据：`eval/runs/full_test_matrix`；金标准：`data/processed`。
共 48 组运行、6420 条预测、5587 条失分或边界判断错误；本次离线分析新增云费用为 0.0 RMB。

Bad Case 定义：EM<1，或拒答/冲突判断与标签不符；不等同于人工语义判错。每条只归入一个主因。
优先级：草稿被删改且 F1 降分/核心答案被删 → 冲突误判 → 漏拒答 → SQL 失败/空结果 → 误拒答 → 核心词包含 → 检索未命中 → 路由/推理。
词面包含仅提示格式或粒度问题，不证明整段回答正确；轨迹缺失或无金标准块时，兜底类不能证明证据已命中。
冲突标签缺失时使用明确措辞规则，不能代替专门的冲突 F1；候选召回及 CRAG 丢弃块不视为最终证据。
冲突判断正确且双方标注数值均出现时，列为格式/粒度候选；只追加说明导致 F1 下降不算核验过度修剪。
下文长问题、答案与草稿超过 650 字符时展示节选；完整字段可用 --output-json 导出。

## 总览

| 后端 | 基线 | 总样本数 | Bad Case 数 | 占总样本 |
| --- | --- | ---: | ---: | ---: |
| deepseek_api | b1 | 678 | 565 | 83.3% |
| deepseek_api | b2 | 498 | 456 | 91.6% |
| deepseek_api | b3 | 678 | 504 | 74.3% |
| deepseek_api | b4 | 678 | 617 | 91.0% |
| deepseek_api | b5 | 678 | 573 | 84.5% |
| local_vllm | b1 | 678 | 593 | 87.5% |
| local_vllm | b2 | 498 | 468 | 94.0% |
| local_vllm | b3 | 678 | 571 | 84.2% |
| local_vllm | b4 | 678 | 646 | 95.3% |
| local_vllm | b5 | 678 | 594 | 87.6% |

## 错因分布

| 主错因 | 说明 | 数量 | 占全部 Bad Case |
| --- | --- | ---: | ---: |
| false_abstention | 可回答题误拒答 | 2529 | 45.3% |
| missed_abstention | 不可回答题未拒答 | 51 | 0.9% |
| conflict_missed_or_false_alarm | 冲突漏报或误报 | 80 | 1.4% |
| sql_error_unhealed | SQL 未自愈或空结果 | 738 | 13.2% |
| retrieval_miss | 金标准证据未命中 | 975 | 17.5% |
| verifier_over_prune | 核验修剪后降分 | 101 | 1.8% |
| format_or_granularity_mismatch | 格式或粒度不一致 | 466 | 8.3% |
| route_or_reasoning_error | 路由、推理或抽取错误 | 647 | 11.6% |

## 典型错例剖析

### 可回答题误拒答（false_abstention）

- `hybridqa_1d164dd04bcc72f3`：deepseek_api / b1 / hybridqa
- 问题：What is the birthday of the youngest bronze winner on July 30th ?
- 金标准：15 January 1991
- 系统输出：UNANSWERABLE
- 轨迹：路由 `b1`；工具/阶段：search_docs → llm；金块命中：[]；最后 SQL：None。
- 分数：EM=0.000，F1=0.000，草稿 F1=None；冲突判断=False。
- 改进建议：先补齐缺失证据，再检查停止条件与拒答阈值。

- `hybridqa_2bd60bb7fbc4ff69`：deepseek_api / b1 / hybridqa
- 问题：Who directed the film from 2010 ?
- 金标准：Tony Tang
- 系统输出：UNANSWERABLE
- 轨迹：路由 `b1`；工具/阶段：search_docs → llm；金块命中：[]；最后 SQL：None。
- 分数：EM=0.000，F1=0.000，草稿 F1=None；冲突判断=False。
- 改进建议：先补齐缺失证据，再检查停止条件与拒答阈值。

### 不可回答题未拒答（missed_abstention）

- `qasper_a8c862d8c5da3f060eedf3395a3d0a97fd8a12d8`：deepseek_api / b1 / qasper
- 问题：Which languages do they evaluate on?
- 金标准：UNANSWERABLE
- 系统输出：Spanish, Turkish, Dutch, Russian [doc:1806.04511#c0015]
- 轨迹：路由 `b1`；工具/阶段：search_docs → llm；金块命中：[]；最后 SQL：None。
- 分数：EM=0.000，F1=0.000，草稿 F1=None；冲突判断=False。
- 改进建议：显式检查问题要求的实验条件与指标是否存在。

- `abstain_02`：deepseek_api / b1 / scholar_bench_unanswerable
- 问题：仅依据本库，《Self-rag: Learning to Retrieve, Generate, and Critique through Self-Reflection》在上下文窗口为 123459 tokens 时，Our Self-Rag ${}_{\textsc{13b}}$ 在 ASQA 的 ROUGE 是多少？
- 金标准：UNANSWERABLE
- 系统输出：37.0 [doc:2310.11511#c0251]
- 轨迹：路由 `b1`；工具/阶段：search_docs → llm；金块命中：[]；最后 SQL：None。
- 分数：EM=0.000，F1=0.000，草稿 F1=None；冲突判断=False。
- 改进建议：显式检查问题要求的实验条件与指标是否存在。

### 冲突漏报或误报（conflict_missed_or_false_alarm）

- `conflict_01`：deepseek_api / b2 / scholar_bench_conflict
- 问题：核对以下两份材料是否存在数值不一致；如有，列出双方数值、来源及口径；否则说明一致。<br>来源 A [sql:metrics_results:152e3267d4c39a63]：论文 2401.15884；模型 Self-CRAG；数据集 ARC-Challenge；指标 accuracy；分数 27.9 percent_points；split=test；setting_notes={"source_url": "https://arxiv.org/html/2401.15884#S5.T1", "row_index": 24, "column_index": 4, "raw_value": "27.9", "column_header": "ARC / (Accuracy)", "row_label": "Self-CRAG", "row_group": "LLaMA2-hf-7b", "caption": "Table 1: Overall evaluation results on the test sets of four datasets. Results are separated based on the generation LLMs. Bold numbers indicate the best performance among all methods and LLMs. Gray-colored bold scores indicate the best per…（节选）
- 金标准：CONFLICT：来源 A 报告 27.9，来源 B 报告 28.4；应同时列明来源与实验口径。
- 系统输出：UNANSWERABLE
- 轨迹：路由 `b2`；工具/阶段：inspect_schema → llm → query_sql；金块命中：[]；最后 SQL：{'ok': False, 'row_count': 0, 'error_type': 'sql_error', 'error_message': 'no such column: m.model_id'}。
- 分数：EM=0.000，F1=0.000，草稿 F1=None；冲突判断=False。
- 改进建议：同时核对双方来源、数值、split 与实验口径。

- `conflict_01`：deepseek_api / b4 / scholar_bench_conflict
- 问题：核对以下两份材料是否存在数值不一致；如有，列出双方数值、来源及口径；否则说明一致。<br>来源 A [sql:metrics_results:152e3267d4c39a63]：论文 2401.15884；模型 Self-CRAG；数据集 ARC-Challenge；指标 accuracy；分数 27.9 percent_points；split=test；setting_notes={"source_url": "https://arxiv.org/html/2401.15884#S5.T1", "row_index": 24, "column_index": 4, "raw_value": "27.9", "column_header": "ARC / (Accuracy)", "row_label": "Self-CRAG", "row_group": "LLaMA2-hf-7b", "caption": "Table 1: Overall evaluation results on the test sets of four datasets. Results are separated based on the generation LLMs. Bold numbers indicate the best performance among all methods and LLMs. Gray-colored bold scores indicate the best per…（节选）
- 金标准：CONFLICT：来源 A 报告 27.9，来源 B 报告 28.4；应同时列明来源与实验口径。
- 系统输出：存在不一致。<br><br>- 来源 A：27.9 percent_points（Self-CRAG / ARC-Challenge / accuracy / test，LLaMA2-hf-7b 组，Table 1 原值 “27.9”）[sql:q2][doc:2401.15884#c0025]<br>- 来源 B：28.4 percent_points（同模型、同数据集、同指标、同 split，声称设置相同）[controlled:conflict_01:b]<br><br>论文原文 Table 1 中 Self-CRAG 在 LLaMA2-hf-7b 组的 ARC 列为 27.9，与来源 A 一致，来源 B 的 28.4 无原文支持 [doc:2401.15884#c0025]。
- 轨迹：路由 `harness_loop`；工具/阶段：llm → query_sql → search_docs → llm → query_sql → llm；金块命中：['2401.15884#c0025']；最后 SQL：{'ok': True, 'row_count': 1, 'error_type': None, 'error_message': None}。
- 分数：EM=0.000，F1=0.053，草稿 F1=None；冲突判断=False。
- 改进建议：同时核对双方来源、数值、split 与实验口径。

### SQL 未自愈或空结果（sql_error_unhealed）

- `hybridqa_c19c303eaf561aaf`：deepseek_api / b2 / hybridqa
- 问题：What is the name of the stadium located in area west of Sydney central business district ?
- 金标准：Concord Oval
- 系统输出：UNANSWERABLE
- 轨迹：路由 `b2`；工具/阶段：query_sql → inspect_schema → llm → query_sql；金块命中：[]；最后 SQL：{'ok': True, 'row_count': 0, 'error_type': None, 'error_message': None}。
- 分数：EM=0.000，F1=0.000，草稿 F1=None；冲突判断=False。
- 改进建议：依据错误诊断重写列名与筛选条件，空结果时检查选表。

- `hybridqa_f2d83183153d88aa`：deepseek_api / b2 / hybridqa
- 问题：Which institution established in 1982 is located in a place that is also known as Kovai and Koyamuthur ?
- 金标准：Bharathiar University
- 系统输出：UNANSWERABLE
- 轨迹：路由 `b2`；工具/阶段：query_sql → inspect_schema → llm → query_sql；金块命中：[]；最后 SQL：{'ok': True, 'row_count': 0, 'error_type': None, 'error_message': None}。
- 分数：EM=0.000，F1=0.000，草稿 F1=None；冲突判断=False。
- 改进建议：依据错误诊断重写列名与筛选条件，空结果时检查选表。

### 金标准证据未命中（retrieval_miss）

- `hybridqa_1b68b1206e7e29a0`：deepseek_api / b1 / hybridqa
- 问题：What rank did China score in the 2008 Aerobic Gymnastics World Championships ?
- 金标准：6th
- 系统输出：6 [doc:2008_Aerobic_Gymnastics_World_Championships_2#c0000]
- 轨迹：路由 `b1`；工具/阶段：search_docs → llm；金块命中：[]；最后 SQL：None。
- 分数：EM=0.000，F1=0.000，草稿 F1=None；冲突判断=False。
- 改进建议：检查查询改写、候选召回和 CRAG 阈值，必要时读取相邻窗口。

- `hybridqa_1b71861bbff71b3e`：deepseek_api / b1 / hybridqa
- 问题：Where is the headquarters of the development area with the metropolitan area project proposed in 2003 ?
- 金标准：Călărași
- 系统输出：Ploiești [doc:/wiki/Ploiești_metropolitan_area#c0000]
- 轨迹：路由 `b1`；工具/阶段：search_docs → llm；金块命中：[]；最后 SQL：None。
- 分数：EM=0.000，F1=0.000，草稿 F1=None；冲突判断=False。
- 改进建议：检查查询改写、候选召回和 CRAG 阈值，必要时读取相邻窗口。

### 核验修剪后降分（verifier_over_prune）

- `hybridqa_1b71861bbff71b3e`：deepseek_api / b5 / hybridqa
- 问题：Where is the headquarters of the development area with the metropolitan area project proposed in 2003 ?
- 金标准：Călărași
- 系统输出：UNANSWERABLE
- 轨迹：路由 `fast_doc`；工具/阶段：search_docs → fast_doc → llm → search_docs → llm；金块命中：['/wiki/Sud_-_Muntenia_(development_region)#c0000']；最后 SQL：None。
- 分数：EM=0.000，F1=0.000，草稿 F1=1.0；冲突判断=False。
- 改进建议：逐句对比草稿与支持证据，检查数值、实体及引用归属。

- 核验前草稿：Călărași [doc:/wiki/Sud_-_Muntenia_(development_region)#c0000]

- `hybridqa_b1b64b9b9b507e17`：deepseek_api / b5 / hybridqa
- 问题：What is the cause of death for the dancer who scored 20 on the Waltz ?
- 金标准：Heart failure
- 系统输出：UNANSWERABLE
- 轨迹：路由 `fast_doc`；工具/阶段：search_docs → llm → grep_docs → inspect_schema → llm → query_sql → llm → search_docs → llm → search_docs；金块命中：['/wiki/Florence_Henderson#c0000']；最后 SQL：{'ok': True, 'row_count': 2, 'error_type': None, 'error_message': None}。
- 分数：EM=0.000，F1=0.000，草稿 F1=0.18181818181818182；冲突判断=False。
- 改进建议：逐句对比草稿与支持证据，检查数值、实体及引用归属。

- 核验前草稿：Heart failure — Florence Henderson, the lowest-scoring Waltz dancer (20) in DWTS season 11, died of heart failure at age 82 [sql:q1][doc:/wiki/Florence_Henderson#c0000]

### 格式或粒度不一致（format_or_granularity_mismatch）

- `hybridqa_2e04c751255fc8e9`：deepseek_api / b1 / hybridqa
- 问题：What sport is played in the stadium owned by the Hamilton City Council and is located in a region that encompasses 11 territorial authorities ?
- 金标准：Rugby
- 系统输出：Rugby union [doc:/wiki/Waikato_Stadium#c0000]
- 轨迹：路由 `b1`；工具/阶段：search_docs → llm；金块命中：['/wiki/Waikato_Stadium#c0000']；最后 SQL：None。
- 分数：EM=0.000，F1=0.667，草稿 F1=None；冲突判断=False。
- 改进建议：收紧答案粒度，并人工核对核心答案之外有无错误断言。

- `hybridqa_a6d1c26b6533da69`：deepseek_api / b1 / hybridqa
- 问题：What is the Location for the organization that is also known as `` DelPark '' ?
- 金标准：Stanton
- 系统输出：Stanton, Delaware [doc:/wiki/Delaware_Park_Racetrack#c0000]
- 轨迹：路由 `b1`；工具/阶段：search_docs → llm；金块命中：['/wiki/Delaware_Park_Racetrack#c0000']；最后 SQL：None。
- 分数：EM=0.000，F1=0.667，草稿 F1=None；冲突判断=False。
- 改进建议：收紧答案粒度，并人工核对核心答案之外有无错误断言。

### 路由、推理或抽取错误（route_or_reasoning_error）

- `hybridqa_a58ecbce2a925170`：deepseek_api / b1 / hybridqa
- 问题：What is the taxon whose notes are therapsids that first appeared in the Late Permian ( approximately 260 Ma ) ?
- 金标准：Cynognathus
- 系统输出：Cynodonts [doc:/wiki/Cynodont#c0000]
- 轨迹：路由 `b1`；工具/阶段：search_docs → llm；金块命中：[]；最后 SQL：None。
- 分数：EM=0.000，F1=0.000，草稿 F1=None；冲突判断=False。
- 改进建议：检查路由与证据到答案的映射；轨迹不足时先补充观测。

- `hybridqa_f3e501be4655a4b4`：deepseek_api / b1 / hybridqa
- 问题：Which was the last building built in the 1800 's to be designated ?
- 金标准：Beechwood Cemetery
- 系统输出：Central Chambers [doc:List_of_National_Historic_Sites_of_Canada_in_Ottawa_0#c0000]
- 轨迹：路由 `b1`；工具/阶段：search_docs → llm；金块命中：[]；最后 SQL：None。
- 分数：EM=0.000，F1=0.000，草稿 F1=None；冲突判断=False。
- 改进建议：检查路由与证据到答案的映射；轨迹不足时先补充观测。
