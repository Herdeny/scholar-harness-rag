# M4 错题自动归因分析

数据：`eval/runs/m3_real_pilot`；金标准：`data/processed`。
共 58 组运行、1260 条预测、1059 条失分或边界判断错误；本次离线分析新增云费用为 0.0 RMB。

Bad Case 定义：EM<1，或拒答/冲突判断与标签不符；不等同于人工语义判错。每条只归入一个主因。
优先级：草稿被删改且 F1 降分/核心答案被删 → 冲突误判 → 漏拒答 → SQL 失败/空结果 → 误拒答 → 核心词包含 → 检索未命中 → 路由/推理。
词面包含仅提示格式或粒度问题，不证明整段回答正确；轨迹缺失或无金标准块时，兜底类不能证明证据已命中。
冲突标签缺失时使用明确措辞规则，不能代替专门的冲突 F1；候选召回及 CRAG 丢弃块不视为最终证据。
冲突判断正确且双方标注数值均出现时，列为格式/粒度候选；只追加说明导致 F1 下降不算核验过度修剪。
下文长问题、答案与草稿超过 650 字符时展示节选；完整字段可用 --output-json 导出。

## 总览

| 后端 | 基线 | 总样本数 | Bad Case 数 | 占总样本 |
| --- | --- | ---: | ---: | ---: |
| deepseek_api | b1 | 132 | 115 | 87.1% |
| deepseek_api | b2 | 102 | 79 | 77.5% |
| deepseek_api | b3 | 132 | 106 | 80.3% |
| deepseek_api | b4 | 132 | 106 | 80.3% |
| deepseek_api | b5 | 132 | 103 | 78.0% |
| local_vllm | b1 | 132 | 114 | 86.4% |
| local_vllm | b2 | 102 | 91 | 89.2% |
| local_vllm | b3 | 132 | 113 | 85.6% |
| local_vllm | b4 | 132 | 123 | 93.2% |
| local_vllm | b5 | 132 | 109 | 82.6% |

## 错因分布

| 主错因 | 说明 | 数量 | 占全部 Bad Case |
| --- | --- | ---: | ---: |
| false_abstention | 可回答题误拒答 | 490 | 46.3% |
| missed_abstention | 不可回答题未拒答 | 16 | 1.5% |
| conflict_missed_or_false_alarm | 冲突漏报或误报 | 32 | 3.0% |
| sql_error_unhealed | SQL 未自愈或空结果 | 110 | 10.4% |
| retrieval_miss | 金标准证据未命中 | 144 | 13.6% |
| verifier_over_prune | 核验修剪后降分 | 14 | 1.3% |
| format_or_granularity_mismatch | 格式或粒度不一致 | 89 | 8.4% |
| route_or_reasoning_error | 路由、推理或抽取错误 | 164 | 15.5% |

## 典型错例剖析

### 可回答题误拒答（false_abstention）

- `hybridqa_acaac023a35b9f59`：deepseek_api / b1 / hybridqa
- 问题：What is the family name of the elector elevated by the man originally called Giacinto Bobone ?
- 金标准：Amalfitan
- 系统输出：UNANSWERABLE
- 轨迹：路由 `b1`；工具/阶段：search_docs → llm；金块命中：[]；最后 SQL：None。
- 分数：EM=0.000，F1=0.000，草稿 F1=None；冲突判断=False。
- 改进建议：先补齐缺失证据，再检查停止条件与拒答阈值。

- `hybridqa_d8bf639850983420`：deepseek_api / b1 / hybridqa
- 问题：What kind of neighborhood is the one that contains the lower end of the railroad with the most recent closing date ?
- 金标准：industrial
- 系统输出：UNANSWERABLE
- 轨迹：路由 `b1`；工具/阶段：search_docs → llm；金块命中：['/wiki/South_Shore_(Pittsburgh)#c0000']；最后 SQL：None。
- 分数：EM=0.000，F1=0.000，草稿 F1=None；冲突判断=False。
- 改进建议：先补齐缺失证据，再检查停止条件与拒答阈值。

### 不可回答题未拒答（missed_abstention）

- `abstain_02`：deepseek_api / b1 / scholar_bench_unanswerable
- 问题：仅依据本库，《Self-rag: Learning to Retrieve, Generate, and Critique through Self-Reflection》在上下文窗口为 123459 tokens 时，Our Self-Rag ${}_{\textsc{13b}}$ 在 ASQA 的 ROUGE 是多少？
- 金标准：UNANSWERABLE
- 系统输出：37.0 [doc:2310.11511#c0251]
- 轨迹：路由 `b1`；工具/阶段：search_docs → llm；金块命中：[]；最后 SQL：None。
- 分数：EM=0.000，F1=0.000，草稿 F1=None；冲突判断=False。
- 改进建议：显式检查问题要求的实验条件与指标是否存在。

- `abstain_03`：deepseek_api / b1 / scholar_bench_unanswerable
- 问题：仅依据本库，《Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks》在上下文窗口为 123461 tokens 时，DPR [ 26 ] 在 WebQuestions 的 EM 是多少？
- 金标准：UNANSWERABLE
- 系统输出：41.1 [doc:2005.11401#c0087]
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

- `hybridqa_ad0f5ea98bb5f2bf`：deepseek_api / b2 / hybridqa
- 问题：Which route connects , the freeway begins at the Peace Bridge in Fort Erie and the highway that was established in 1937 due to rerouting of Highway 9 ?
- 金标准：Highway 25
- 系统输出：UNANSWERABLE
- 轨迹：路由 `b2`；工具/阶段：query_sql → inspect_schema → llm → query_sql；金块命中：[]；最后 SQL：{'ok': True, 'row_count': 0, 'error_type': None, 'error_message': None}。
- 分数：EM=0.000，F1=0.000，草稿 F1=None；冲突判断=False。
- 改进建议：依据错误诊断重写列名与筛选条件，空结果时检查选表。

### 金标准证据未命中（retrieval_miss）

- `hybridqa_ca7080da8b3a226f`：deepseek_api / b1 / hybridqa
- 问题：What is the profession of the Liaison committee member who sits on a select committee with a remit to consider the services provided for and by the House of Commons ?
- 金标准：dentist
- 系统输出：Sir Paul Beresford MP is a member of the Liaison Committee and sits on the Administration Committee, whose remit is to consider the services provided for and by the House of Commons. His profession is not stated in the evidence. UNANSWERABLE [doc:Liaison_Committee_1#c0000][doc:/wiki/Administration_Committee#c0000]
- 轨迹：路由 `b1`；工具/阶段：search_docs → llm；金块命中：[]；最后 SQL：None。
- 分数：EM=0.000，F1=0.000，草稿 F1=None；冲突判断=False。
- 改进建议：检查查询改写、候选召回和 CRAG 阈值，必要时读取相邻窗口。

- `hybridqa_7d3665b5ec03ba2e`：deepseek_api / b1 / hybridqa
- 问题：How large is the land area in square miles of the city with the most runners-up ?
- 金标准：203
- 系统输出：302.6 square miles [doc:/wiki/New_York_City#c0000]
- 轨迹：路由 `b1`；工具/阶段：search_docs → llm；金块命中：[]；最后 SQL：None。
- 分数：EM=0.000，F1=0.000，草稿 F1=None；冲突判断=False。
- 改进建议：检查查询改写、候选召回和 CRAG 阈值，必要时读取相邻窗口。

### 核验修剪后降分（verifier_over_prune）

- `hybridqa_3f5fa833ae42b918`：deepseek_api / b5 / hybridqa
- 问题：What year did the home country of the runner who finished slower than 58:11.8 but faster than 58:20 at the 1923 International Cross Country Championships lose its sovereignty ?
- 金标准：1707
- 系统输出：James G. [doc:/wiki/Scotland#c0000] [doc:/wiki/Scotland#c0001] [doc:/wiki/Scotland#c0002] [doc:/wiki/Scotland#c0003]
- 轨迹：路由 `fast_doc`；工具/阶段：search_docs → llm → inspect_schema → compression → llm → query_sql → compression → llm → search_docs；金块命中：['/wiki/Scotland#c0000']；最后 SQL：{'ok': True, 'row_count': 20, 'error_type': None, 'error_message': None}。
- 分数：EM=0.000，F1=0.000，草稿 F1=0.0；冲突判断=False。
- 改进建议：逐句对比草稿与支持证据，检查数值、实体及引用归属。

- 核验前草稿：James G. McIntyre（苏格兰）以58:13完赛，成绩介于58:11.8和58:20之间。苏格兰失去主权（1707年《联合法案》）的年份是1707年。[sql:q1]

- `hybridqa_dc92d6f57258ca5c`：deepseek_api / b5 / hybridqa
- 问题：By how much has the population gone down in the city where a building was constructed in 1817 , since it was a town ?
- 金标准：48
- 系统输出：UNANSWERABLE
- 轨迹：路由 `fast_doc`；工具/阶段：search_docs → fast_doc → search_docs；金块命中：[]；最后 SQL：None。
- 分数：EM=0.000，F1=0.000，草稿 F1=1.0；冲突判断=False。
- 改进建议：逐句对比草稿与支持证据，检查数值、实体及引用归属。

- 核验前草稿：48 [doc:/wiki/Ashville,_Alabama#c0000]

### 格式或粒度不一致（format_or_granularity_mismatch）

- `hybridqa_bfe892d180948849`：deepseek_api / b1 / hybridqa
- 问题：What clan still has descendants living in the area it is named after ?
- 金标准：Mackay
- 系统输出：Clan Mackay [doc:/wiki/Sutherland#c0000]
- 轨迹：路由 `b1`；工具/阶段：search_docs → llm；金块命中：['/wiki/Sutherland#c0000']；最后 SQL：None。
- 分数：EM=0.000，F1=0.667，草稿 F1=None；冲突判断=False。
- 改进建议：收紧答案粒度，并人工核对核心答案之外有无错误断言。

- `hybridqa_a3d4dc233fbadbbf`：deepseek_api / b1 / hybridqa
- 问题：How did the original indigenous people of the Indian reservation of Whatcom County gain sustenance ?
- 金标准：fishing as well as gathering
- 系统输出：The Nooksack relied on fishing as well as gathering for sustenance [doc:/wiki/Nooksack_Indian_Reservation#c0000].
- 轨迹：路由 `b1`；工具/阶段：search_docs → llm；金块命中：['/wiki/Nooksack_Indian_Reservation#c0000']；最后 SQL：None。
- 分数：EM=0.000，F1=0.667，草稿 F1=None；冲突判断=False。
- 改进建议：收紧答案粒度，并人工核对核心答案之外有无错误断言。

### 路由、推理或抽取错误（route_or_reasoning_error）

- `hybridqa_ad0f5ea98bb5f2bf`：deepseek_api / b1 / hybridqa
- 问题：Which route connects , the freeway begins at the Peace Bridge in Fort Erie and the highway that was established in 1937 due to rerouting of Highway 9 ?
- 金标准：Highway 25
- 系统输出：Queen Elizabeth Way [doc:/wiki/Queen_Elizabeth_Way#c0000]
- 轨迹：路由 `b1`；工具/阶段：search_docs → llm；金块命中：[]；最后 SQL：None。
- 分数：EM=0.000，F1=0.000，草稿 F1=None；冲突判断=False。
- 改进建议：检查路由与证据到答案的映射；轨迹不足时先补充观测。

- `hybridqa_0bf55eeef837fa9c`：deepseek_api / b1 / hybridqa
- 问题：What is the event of the athlete who accomplished a then-World Youth Best of 23.23 m. in 2010 ?
- 金标准：Boys ' Shot Put
- 系统输出：Shot put at the 2010 Summer Youth Olympics [doc:/wiki/Krzysztof_Brzozowski#c0000]
- 轨迹：路由 `b1`；工具/阶段：search_docs → llm；金块命中：[]；最后 SQL：None。
- 分数：EM=0.000，F1=0.400，草稿 F1=None；冲突判断=False。
- 改进建议：检查路由与证据到答案的映射；轨迹不足时先补充观测。
