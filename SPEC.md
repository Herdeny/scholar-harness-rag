# Scholar-Harness-RAG 工程规格说明书（SPEC）

## 1. 项目定位与目标

- **项目名称**：`scholar-harness-rag`
- **简历题目参考**：面向科研文献与实验基准的动态 Agent Harness 多源 RAG 系统
- **核心目标**：
  针对传统切块向量 RAG 无法做结构化数值筛选统计、纯 Text-to-SQL 无法理解论文正文方法与实验口径、以及固定多阶段串行流水线（Workflow）延迟高且缺乏自主探索能力的问题，构建一套 **动态 Agent Harness 架构的异构多源检索与可验证推理系统**。
  系统打通 **非结构化科研论文库（章节树 Markdown）** 与 **结构化实验指标库（SQLite）**，融合 `Adaptive 快慢路由`、`多工具按需渐进探索`、`只读 Sub-agent 隔离取证`、`分层工作记忆与上下文压缩`、`确定性 Hook 护栏`、`Turn/Step 两级 Trace` 与 `Self-RAG 句级引用/冲突核验`，并在公开学术基准（**HybridQA + QASPER**）及多源科研边界集上完成严格的横向对比与消融实验。

---

## 2. 多 Agent 统筹与开发规范（强制要求）

1. **统筹者（Coordinator）**：
   - 运行在主项目工作区的 Antigravity 会话（模型：`gemini-4-carbon`，推理强度：`high`）。
   - 职责：把控整体架构、按里程碑拆解自包含的子任务 SPEC、通过 Orca Orchestration 调度开发 subagent、审查代码与测试覆盖率、核验评测实验数据真实性与可复现性。
2. **执行 Subagent（Orca Workers）**：
   - 所有具体代码编写、数据处理脚本、单元测试与前端页面实现，统一通过 `orca orchestration worker-start` 派发给 **Codex**，**必须显式指定 `--agent codex --model gpt-6.1-sol --effort high`**。
   - 严禁在 shell 中使用 heredoc（`<<` 或 `<<<`）传递多行文本；多行任务说明统一先写入临时文件，再通过 `--spec-file` / `--body-file` 或 `git commit -F` 传递。
   - 独立并行模块可使用 `--worktree new-child --name <module-name>` 在独立 Git worktree 中开发并经统筹者验收合并；串行收尾或环境联调可指定明确目标工作区。

---

## 3. 硬件分工、运行环境与预算护栏

1. **预算硬约束**：
   - 整个项目周期云端 API 总支出严格控制在 **300 RMB 以内**。
   - **DeepSeek API 大规模评测/跑批仅允许在夜间优惠谷时执行**：代码中必须内置 `Cost & Off-Peak Guard`（实时累计 Token 与预估人民币花费、单次运行预算上限熔断、本地磁盘请求结果缓存与断点续跑、非谷时跑批默认拦截并需显式 `--allow-peak` 才可放行小样本测试）。
2. **算力与模型部署**：
   - **本地检索与精排服务（RTX 5070 12G 或可配置独立 GPU 设备/端点）**：
     - 稠密向量模型：`BAAI/bge-m3`
     - 重排序模型：`BAAI/bge-reranker-v2-m3`
     - 可选轻量本地路由/相关性判定模型（1.5B~3B），检索与精排全程零 API 费用。
     - 通过配置项 `EMBEDDING_DEVICE` / `RERANK_DEVICE` 或独立本地 HTTP 服务解耦，兼容单机双卡与跨机部署。
   - **本地开源生成模型（RTX 4090 24G）**：
     - 使用 vLLM 部署 7B~14B 开源指令模型（如 `Qwen2.5-7B-Instruct` 或 `Qwen2.5-14B-Instruct-AWQ`），承担**白天日常开发调试、单元测试、小样本冒烟评测**，以及最终实验表中的 **“本地开源模型 vs 云端 DeepSeek API”** 成本/效果对照行。
   - **权重与数据下载规范**：
     - 国内网络环境下模型权重优先使用 **ModelScope** 下载；统一封装 OpenAI-compatible LLM Client，通过配置文件切换 `local_vllm` 与 `deepseek_api`。
   - **安全红线**：严禁在代码、配置文件、日志或 Git 历史中硬编码任何 API Key 或凭据，一律通过环境变量（`.env`，加入 `.gitignore`）读取。

---

## 4. 数据底座与评测集设计（公开基准 + 领域多源库）

1. **公开基准 1 — `HybridQA`（通用表格+文本跨源多跳基准）**：
   - 固定随机种子抽取分层评测集（建议 300 题，另留 50 题开发调优集，严格隔离防过拟合）；
   - 维基表格规范化入库 SQLite，关联段落入库文档检索索引，检验跨 SQL 与自由文本的多跳联合推理能力。
2. **公开基准 2 — `QASPER`（科研论文长文问答基准）**：
   - 固定随机种子抽取 150~200 题，保留论文完整 Section / Paragraph / Caption 层级结构，检验长论文渐进式阅读与证据定位能力。
3. **领域特色库 — `Scholar-Bench`（AI/Agent 科研文献全文 + 实验基准 SQLite 库）**：
   - 采集 30~50 篇 AI / Agent 领域开源 **arXiv HTML / LaTeX 源码**并转为结构干净的章节化 Markdown（完整保留章节层级、公式与表格，规避 PDF 双栏解析噪声）；
   - 同步构建对齐的 **SQLite 实验基准数据库**（包含 `papers`、`models`、`datasets`、`metrics_results`、`citations` 等规范表）；
   - 基于该库通过确定性脚本与人工复核规范构造 3 个专项评测子集：
     - **多轮指代追问集**（如 30~40 组 × 3~4 轮对话，覆盖指代消解、条件递进筛选、跨论文对比，专测上下文压缩前后的对话一致性）；
     - **跨源数值冲突集**（构造或采集正文结论与表格数值冲突、不同论文对同一基线报分冲突样本，专测冲突识别率）；
     - **不可回答与越界拒答集**（缺失实验条件、未测试指标或库外问题，专测校准拒答率）。

---

## 5. 核心系统架构与模块规格

### 5.1 模块一：Adaptive 快慢通道路由器（Complexity Router）
- 在入口判定请求类型并分流至三条路径：
  1. `fast_sql`：单表/双表直接统计筛选，无需读正文；
  2. `fast_doc`：单跳概念定义或单一章节直查；
  3. `harness_loop`：跨“表格筛选 + 正文方法精读”、多篇论文横向对比、多轮复杂核查或快通道置信度不足自动升级（Fallback Escalation）。
- 输出结构化路由决策与耗时记录，支持消融对比“全走重循环 vs Adaptive 分流”的延迟与 Token 收益。

### 5.2 模块二：多源原子工具箱（原生支持 MCP 协议暴露）
所有工具既可供内部 Harness 直接调用，也通过标准 MCP Python SDK 暴露为独立 MCP Server：
1. `search_docs(query, paper_ids=None, section_types=None, top_k=5)`：
   - `SQLite FTS5 / BM25` 稀疏检索 + `BGE-M3` 稠密向量检索 → `RRF` 融合 → `BGE-Reranker-v2-m3` 精排；
   - 内置 **CRAG 式相关性分级过滤**：低于相关性阈值的干扰块直接剔除（记入 Trace 备查），若全部低相关则返回明确信号提示改写 Query。
2. `grep_docs(pattern, paper_ids=None, is_regex=False)`：
   - 精确字符串/正则表达式检索，解决稠密向量对公式符号、超参名称、模型缩写、特定数值不敏感的短板。
3. `read_doc_window(paper_id, chunk_id, before=1, after=2)` / `list_paper_sections(paper_id)`：
   - 渐进式披露（Progressive Disclosure）：先看论文目录树或命中锚点，再按需前后翻页读取相邻上下文，避免整篇论文灌入上下文。
4. `inspect_schema(table_names=None)` & `query_sql(sql)`：
   - 只读 SQLite 查询接口；当 SQL 语法错误、列名不存在或结果异常为空时，返回结构化错误诊断与对应表 Schema 样本，驱动模型完成 **SQL 自愈重写**。

### 5.3 模块三：动态 Agent Harness 内核
1. **结构化工作记忆（`AgentState`）与分层上下文压缩**：
   - 显式维护 `verified_facts`（每条事实强制绑定 `source_id` 与原文/SQL 摘要）、`pending_subgoals`、`query_history`、`conflict_notes`；
   - 当上下文 Token 超过水位线时，自动触发压缩：折叠历史轮次的原始长文本返回，仅保留结构化账本与最近一轮热观测，保证多步/多轮推理不失忆、不爆窗。
2. **只读探索 Sub-agent（Isolated Read-Only Sub-agent）**：
   - 当主 Agent 需要横向对比多篇论文（例如“对比论文 A、B、C 在长上下文处理上的方法差异”）时，可并发派发只读 Sub-agent 分别在独立干净上下文中精读单篇论文，仅向主 Agent 返回结构化提纯证据 `{paper_id, findings, citations}`，避免几十页原文污染主推理上下文。
3. **确定性运行时护栏（Hooks & Guardrails）**：
   - **SQL 安全白名单 Hook**：基于 SQL 解析/严格前缀与语句检查，仅放行只读 `SELECT / WITH ... SELECT`，并在底层使用 SQLite 只读连接（`mode=ro`）双重兜底；
   - **死循环熔断器（Loop Breaker）**：检测连续重复或高度相似的无进展工具调用，自动注入切换策略提示或强制收敛；
   - **步数与预算硬限制**：单轮最大工具步数、子 Agent 并发上限与单题最大 Token 上限控制。
4. **Turn / Step 两级可观测轨迹（Pipeline & Harness Trace）**：
   - 每次问答落盘完整 JSONL 轨迹：路由结果、每步思考与工具入参/出参、Rerank 分数与被筛除片段、SQL 报错与自愈前后对比、Sub-agent 子轨迹、记忆压缩前后 Token 变化、各阶段耗时。
   - 提供 CLI 调试命令（如查看轨迹、语料统计、记忆状态）与轻量 Web 回放视图。

### 5.4 模块四：Self-RAG 句级核验与冲突/拒答控制器（Verifier）
- 强制回答中的事实性陈述与数值按句标注来源标签（如 `[doc:2401.xxxxx#c12]` 或 `[sql:q2]`）。
- 输出前过一道核验：
  1. **引用真实性与蕴含核验**：检查引用的 ID 是否真实存在于本轮工具观测中，且内容支持该陈述；若存在无依据断言，触发一次针对性补查或删改；
  2. **跨源冲突显式呈报**：若正文与实验表或不同文献间数据矛盾，明确列出双方数据及出处，不盲目选边编造；
  3. **证据不足校准拒答**：关键链路缺失时明确拒答并说明缺少的证据维度。

---

## 6. 对照基线与自动化评测矩阵（Eval Suite）

评测脚本必须支持一键复现以下 **5 条系统基线**（以及在 `B5` 上的模块消融与 `4090 本地小模型 vs DeepSeek API` 对照）：

- **B1 — `Naive Vector RAG`**：表格拍平为文本，与论文段落统一固定窗口切块，单轮稠密向量 Top-K 检索后直接生成。
- **B2 — `Pure Text-to-SQL`**：仅暴露 SQLite Schema 与 SQL 查询能力，不检索非结构化正文。
- **B3 — `Fixed 7-Stage Pipeline RAG`**：固定串行编排（`Guardrails → NLU/Rewrite → Hybrid Retrieve → Rerank → Reflect → Generate → Memory`），作为检验“动态 Harness 相比传统固定阶段流水线优势”的直接对照基线。
- **B4 — `Dynamic Harness RAG (No Router)`**：关闭入口快慢路由，所有问题均进入动态多源工具探索循环。
- **B5 — `Full Scholar-Harness-RAG`**：完整系统（`Adaptive 路由 + 动态多源工具箱 + Sub-agent + 记忆压缩 + Hook 护栏 + Self-RAG 句级核验`）。

### 必出量化指标
1. **质量与可靠性指标**：
   - `Exact Match (EM)` & `Token F1`（及复杂问答题的规则/Judge 准确率）
   - `Retrieval Recall@5`（双路混合 + Rerank 消融增益）
   - `SQL Execution Success Rate` & `SQL Self-Heal Rate`（首次报错后自愈成功的比例）
   - `Citation Precision / Sentence Faithfulness`（句级引用核验准确率）
   - `Abstention F1 / Accuracy`（不可回答与越界样本拒答准确率）
   - `Conflict Detection F1`（跨源冲突检出率）
   - `Memory Compression Consistency`（多轮对话压缩前后回答一致性保持率）
2. **效率与成本指标**：
   - `Avg Tool Steps`（平均工具调用步数）
   - `P50 / P95 End-to-End Latency (s)`
   - `Avg Prompt / Completion Tokens` & `Token Reduction %`（路由与记忆压缩带来的开销降幅）

---

## 7. 建议目录结构

```text
scholar-harness-rag/
├── SPEC.md
├── README.md
├── pyproject.toml
├── .env.example
├── configs/
│   ├── default.yaml          # 模型端点、检索阈值、步数预算与谷时护栏配置
│   └── eval_matrix.yaml      # B1~B5 及消融实验配置
├── data/
│   ├── scripts/              # HybridQA / QASPER 抽样转换、arXiv HTML->MD 与 SQLite 建库脚本
│   └── processed/            # 本地处理后的索引、SQLite 数据库与评测集（大文件入 .gitignore）
├── src/scholar_harness/
│   ├── llm/                  # OpenAI-compatible 统一客户端、谷时与预算护栏、缓存器
│   ├── retrieval/            # BM25/FTS5、BGE-M3 向量库、RRF 融合、Cross-Encoder Reranker、CRAG 过滤
│   ├── db/                   # SQLite 只读执行器（mode=ro）、Schema 摘要与错误诊断
│   ├── tools/                # search_docs, grep_docs, read_doc_window, query_sql 原子封装
│   ├── harness/              # Adaptive Router, AgentState, 记忆压缩, Sub-agent 调度, Hooks, Loop Breaker, Trace
│   ├── verifier/             # Self-RAG 句级引用校验、冲突仲裁与校准拒答
│   ├── baselines/            # B1 Naive RAG, B2 Pure SQL, B3 Fixed 7-Stage Pipeline 实现
│   ├── mcp_server/           # 标准 MCP Server 暴露多源检索与核查工具
│   └── ui/                   # FastAPI + 轻量交互与两级 Trace 可视化回放页
├── eval/
│   ├── run_eval.py           # 断点续跑评测主入口
│   ├── metrics.py            # EM/F1/Recall/Citation/Abstention/Conflict/Latency/Cost 计算
│   └── analyze_badcases.py   # 错误类型自动归因与报告生成
└── tests/                    # 覆盖 SQL 护栏、自愈、检索融合、记忆压缩、引用校验与路由的单元测试
```

---

## 8. 分阶段里程碑与验收标准（14~18 天周期）

### Milestone 1（Day 1~4）：底座搭建、数据入库、本地检索服务与 B1/B2 基线
- 完成仓库初始化、环境依赖、统一 LLM Client 及**谷时/预算护栏与请求缓存**（带单测）。
- 跑通 `HybridQA`、`QASPER` 固定种子评测子集构建脚本，以及 30~50 篇 arXiv HTML/LaTeX → 结构化 Markdown + SQLite 实验基准库入库脚本。
- 联调本地 `BGE-M3` + `BM25` + `RRF` + `BGE-Reranker-v2-m3` 混合检索链路。
- 实现并在开发小样本上跑通 `B1 (Naive Vector RAG)` 与 `B2 (Pure Text-to-SQL)`，产出首份基线耗时与分数表。

### Milestone 2（Day 5~9）：动态 Harness 内核、4 类工具、Sub-agent、记忆压缩、Trace 与 B3 对照
- 完成 4 类原子工具、SQL 只读白名单 Hook + 报错自愈、Loop Breaker、分层记忆压缩、只读探索 Sub-agent 与 JSONL 两级 Trace。
- 实现 `B3 (Fixed 7-Stage Pipeline RAG)` 对照基线。
- 单元测试全绿；利用本地 4090 模型或小批量测试跑通 `B3 vs B4` 冒烟对比，确认动态 Harness 在跨表+跨文档问题上明显优于固定串行流水线。

### Milestone 3（Day 10~13）：Adaptive 路由、Self-RAG 核验、边界测试集与谷时全量消融
- 完成 `Adaptive Router` 与 `Self-RAG 句级引用/冲突/拒答核验器`。
- 完成多轮指代追问集、跨源冲突集与不可回答集构造与校验。
- 在夜间谷时使用 DeepSeek API（并补充一组 4090 本地开源模型对照）跑完 B1~B5 及核心模块消融实验，输出完整可复现的指标对比表与原始 Trace 归档。

### Milestone 4（Day 14~18）：MCP Server、可视化回放演示台、错题归因与文档收口
- 封装并实测标准 `MCP Server` 接口。
- 完成轻量 Web 交互与 Trace 回放页（直观展示路由路径、每步工具调用、被筛除的干扰块、SQL 自愈对比、Sub-agent 提纯结果及句级高亮引用）。
- 生成 Bad Case 自动归因分析报告，完善简洁直接的 `README.md`（直接陈述项目架构、复现命令与实测消融表，不写营销修饰语）。
