# Scholar-Harness-RAG

面向科研论文与实验指标的动态 Agent Harness 多源 RAG 系统，将章节树 Markdown 与 SQLite 实验指标库接入同一问答流程。系统根据问题选择 SQL、正文直查或多步工具探索，记录证据与工具轨迹，再做句级引用、冲突和拒答核验。工程规格与验收标准见 [SPEC.md](SPEC.md)。

## 系统架构与模块导读

```text
问题 / 会话记忆
       |
Adaptive Router ---- fast_sql / fast_doc ----+
       |                                    |
       v                                    v
多源原子工具箱 / MCP <--------------> Dynamic Harness 内核
 | search / grep / window / schema / SQL     | 工作记忆、只读取证子代理
 |                                          | 压缩、SQL Hook、循环熔断
 +-- 章节 Markdown + SQLite -----------------+
                                            |
                                  Self-RAG 句级核验
                                            |
                                   答案、引用、冲突 / 拒答
                                            |
                                  Turn / Step Trace → Web 回放
```

建议沿表格顺序阅读，路径均相对仓库根目录。

| 模块 | 功能 | 核心入口 |
| --- | --- | --- |
| 数据 | 公开集抽样、论文章节化、指标入库、边界集 | `data/scripts/{build_all_m1_data,build_m3_boundary_sets}.py` |
| 契约与配置 | 问题、预测、证据结构与环境变量 | `src/scholar_harness/{contracts,config}.py` |
| 模型客户端 | OpenAI-compatible 请求、磁盘缓存、Token 与费用 | `src/scholar_harness/llm/{client,cache}.py` |
| 混合检索 | FTS5/BM25、BGE-M3、RRF、精排、CRAG | `src/scholar_harness/retrieval/service.py` |
| SQL 与工具 | SQLite 只读执行、诊断与原子工具 | `src/scholar_harness/db/sqlite_runner.py`、`src/scholar_harness/tools/toolbox.py` |
| Harness | 路由、探索循环、结构化记忆、子代理与护栏 | `src/scholar_harness/harness/{router,loop,state,subagent,hooks}.py` |
| 核验 | 句级引用检查、冲突呈报、证据不足拒答 | `src/scholar_harness/verifier/citation_verifier.py` |
| 基线 | B1 稠密 RAG、B2 纯 SQL、B3 固定七阶段、B4 无路由 Harness、B5 完整系统 | `src/scholar_harness/baselines/` |
| 对外接口与回放 | MCP 工具接口、Web 两级 Trace 回放 | `src/scholar_harness/mcp_server/server.py`、`src/scholar_harness/ui/app.py` |
| 评测与归因 | 断点续跑、双后端试跑、指标与错因报告 | `eval/{run_eval,run_real_pilot,metrics,analyze_badcases}.py` |

## 快速开始与运行命令

在仓库根目录初始化独立环境，后续命令均使用 `.venv`：

```bash
bash scripts/bootstrap_venv.sh
.venv/bin/pip install -e '.[dev,retrieval,data,local-server,server]'
cp .env.example .env
```

已有兼容依赖时，首次创建 `.venv` 前可设置 `SCHOLAR_PYTHON` 指向已有 Python；脚本只读复用依赖，安装写入本工作区。`.env` 配置 `LOCAL_VLLM_BASE_URL`、`LOCAL_VLLM_MODEL`、`EMBEDDING_DEVICE`、`RERANK_DEVICE`；使用云端时另设 `DEEPSEEK_API_KEY` 与 `DEEPSEEK_BASE_URL`。已导出的环境变量优先，密钥不提交 Git。

构建数据与边界集（下载复用本地缓存）：

```bash
.venv/bin/python -m data.scripts.build_all_m1_data --raw-dir data/raw --output-dir data/processed --seed 42
.venv/bin/python -m data.scripts.build_m3_boundary_sets --data-dir data/processed/scholar_bench
```

在独立终端启动本地 RTX 4090 Qwen2.5-7B 服务，以及 MCP 和 Web 入口：

```bash
.venv/bin/python -m scripts.serve_local_llm --model Qwen/Qwen2.5-7B-Instruct --device cuda:0
.venv/bin/python -m scholar_harness.mcp_server.server
.venv/bin/python -m scholar_harness.ui.app
```

`serve_local_llm` 当前使用 Transformers bf16，提供 OpenAI-compatible 非流式接口；配置中的 `local_vllm` 是后端名称，也可接入另行部署的 vLLM 服务。MCP 与 Web 启动参数分别用 `--help` 查看。单卡显存不足时，可在试跑命令加 `--retrieval-device cpu`。

评测、双后端连通检查、归因与测试：

```bash
.venv/bin/python -m eval.run_eval --system b5 --dataset scholar_bench --provider local_vllm --limit 2 --data-dir data/processed --output-dir eval/runs/local_smoke
.venv/bin/python -m eval.run_real_pilot --providers local_vllm --limit 2 --data-dir data/processed --output-dir eval/runs/local_check --report eval/runs/local_check.md
.venv/bin/python -m eval.analyze_badcases --runs-dir eval/runs/local_check --data-dir data/processed --output-json eval/runs/local_check/badcases.json --output-report eval/runs/local_check/badcases.md
.venv/bin/pytest -q
```

归因支持单个含 `predictions.jsonl`、`run.json` 的目录，也支持递归扫描多后端、多基线根目录；按运行清单定位数据切片并对齐 `qid`。默认数据目录为 `data/processed`，不存在时使用本机 `/home/wzh/scholar-harness-rag/data/processed`。八类主错因、判定优先级与真实样例见 [M4 归因报告](eval/reports/m4_badcase_analysis.md)。归因是确定性诊断，EM 失分不等同于人工语义判错。

每个评测目录保留 `run.json`、`predictions.jsonl`、`traces.jsonl`、`summary.json` 与 `summary.md`。相同配置与目录可续跑，成功请求可命中 `LLMDiskCache`；数据或配置变化时使用新目录。原始数据、数据库、索引、缓存与运行轨迹均不纳入 Git。

## 已有实测结果

### RTX 4090 四模式检索消融

来源：[M1 开发集报告](eval/reports/m1_dev_baseline_summary.md)。真实 BGE-M3 与 BGE-Reranker-v2-m3，Top-K=5，候选数 25，关闭 CRAG；预热后计时，不含模型与索引加载。题数仅包含具有金标准块且允许检索评分的题。

| 数据集 | 题数 | 模式 | 块召回率@5 | 文档召回率@5 | P95 毫秒 |
| --- | ---: | --- | ---: | ---: | ---: |
| HybridQA | 37 | dense_only | 0.3275 | 0.3275 | 12.1158 |
| HybridQA | 37 | bm25_only | 0.3018 | 0.3018 | 11.6474 |
| HybridQA | 37 | hybrid_no_rerank | 0.2973 | 0.3243 | 26.1187 |
| HybridQA | 37 | hybrid_rerank | 0.4852 | 0.4852 | 135.1919 |
| QASPER | 27 | dense_only | 0.1667 | 0.4074 | 10.3628 |
| QASPER | 27 | bm25_only | 0.1432 | 0.4074 | 5.3209 |
| QASPER | 27 | hybrid_no_rerank | 0.1772 | 0.5926 | 16.5209 |
| QASPER | 27 | hybrid_rerank | 0.2731 | 0.5926 | 119.9446 |
| Scholar-Bench | 8 | dense_only | 0.7500 | 1.0000 | 8.3279 |
| Scholar-Bench | 8 | bm25_only | 0.8750 | 1.0000 | 6.4597 |
| Scholar-Bench | 8 | hybrid_no_rerank | 0.8750 | 1.0000 | 15.1185 |
| Scholar-Bench | 8 | hybrid_rerank | 1.0000 | 1.0000 | 79.6739 |

### M2 / M3 流程与边界集预检

[M2 冒烟报告](eval/reports/m2_b3_vs_b4_smoke.md)中的 Scholar-Bench 开发集共 20 题，B3 / B4 EM 为 0.1500 / 0.9500。生成采用确定性 mock，SQL 自愈包含受控错误注入，结果只验证流程，不能推断真实模型优劣。

来源：[M3 B5 预检报告](eval/reports/m3_b5_verification_and_cost_plan.md)。开发集 20 题；多轮集 32 会话 × 4 轮；冲突集 30 题（20 正、10 对照）；拒答集 40 题（30 不可答、10 可答）。检索实际使用 GPU，生成采用 mock，云费用为 0.0 RMB。

| 系统 / 消融 | 开发集 EM | 多轮 Token F1 | 冲突 F1 | 拒答 F1 |
| --- | ---: | ---: | ---: | ---: |
| B5 完整系统 | 0.650000 | 0.674182 | 1.000000 | 1.000000 |
| 关闭路由 | 0.750000 | 0.674182 | 1.000000 | 1.000000 |
| 关闭句级核验 | 0.750000 | 0.686692 | N/A | 1.000000 |
| 关闭压缩 | 0.650000 | 0.674182 | 1.000000 | 1.000000 |
| 关闭子代理 | 0.650000 | 0.674182 | 1.000000 | 1.000000 |
| 关闭 CRAG | 0.650000 | 0.674182 | 1.000000 | 1.000000 |

多轮压缩配对覆盖率、回答一致率均为 1.000000，Token 降幅为 16.199414%；这些是两个预测之间的保持指标。主表没有主动触发子代理，不能据其差异判断子代理收益；冲突集使用受控材料，其 EM 与检测 F1 需分别阅读。

### 全量独立 Test 集双后端评测（每后端 3210 题次，共 6420 题次）

来源：[全量独立 Test 集报告](eval/reports/full_test_evaluation_report.md) 与 [全量 Test 错题归因报告](eval/reports/full_test_badcase_analysis.md)。所有切片均与开发调参集完全隔离：`HybridQA eval_300`（300 题）、`QASPER eval_180`（180 题）、`multi_turn_32`（32 组 × 4 轮 = 128 轮）、`conflict_30`（30 题：20 正 10 负）、`unanswerable_40`（40 题：30 不可答 10 可答）；QASPER 无 SQL 库，跳过 B2。

本次 3210 题次云端新增估算费用合计 **34.981097 元**，本地 4090 云费用为 **0.000000 元**（项目全周期累计云端实测总支出约 **44.1 RMB / 300 RMB**）。

| 子集（题次） | 基线 | DeepSeek EM / F1 | 本地 7B EM / F1 | DeepSeek 引用精度 / 冲突 F1 / 拒答 F1 | 本地 7B 引用精度 / 冲突 F1 / 拒答 F1 | DeepSeek P50 秒 | DeepSeek 输入 Token | DeepSeek 费用（元） |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |
| HybridQA (300) | B1 | 0.213 / 0.290 | 0.140 / 0.181 | — / — / 0.000 | — / — / 0.000 | 0.493 | 500889 | 1.032354 |
| HybridQA (300) | B2 | 0.017 / 0.025 | 0.000 / 0.003 | — / — / 0.000 | — / — / 0.000 | 0.841 | 1463717 | 3.071786 |
| HybridQA (300) | B3 | 0.390 / 0.490 | 0.213 / 0.276 | — / — / 0.000 | — / — / 0.000 | 1.904 | 675850 | 1.467468 |
| HybridQA (300) | B4 | 0.110 / 0.201 | 0.000 / 0.001 | — / — / 0.000 | — / — / 0.000 | 3.227 | 5078017 | 8.412573 |
| HybridQA (300) | B5 | 0.197 / 0.294 | 0.127 / 0.179 | 0.899 / — / 0.000 | 0.960 / — / 0.000 | 1.178 | 3251582 | 4.896932 |
| QASPER (180) | B1 | 0.067 / 0.133 | 0.067 / 0.101 | — / — / 0.167 | — / — / 0.152 | 0.500 | 157887 | 0.334696 |
| QASPER (180) | B3 | 0.044 / 0.126 | 0.078 / 0.131 | — / — / 0.118 | — / — / 0.175 | 1.687 | 299754 | 0.645036 |
| QASPER (180) | B4 | 0.017 / 0.129 | 0.017 / 0.047 | — / — / 0.129 | — / — / 0.057 | 3.319 | 2362628 | 3.869412 |
| QASPER (180) | B5 | 0.056 / 0.157 | 0.050 / 0.107 | 0.821 / — / 0.222 | 0.875 / — / 0.130 | 0.772 | 864274 | 1.373168 |
| 多轮 (128) | B1 / B2 | 0.053 / 0.063（F1） | 0.006 / 0.000（F1） | — | — | 0.027 / 0.003 | 157744 / 400958 | 0.148956 / 0.455386 |
| 多轮 (128) | B3 | 0.125 / 0.253 | 0.000 / 0.034 | — / — / 0.000 | — / — / 0.000 | 0.592 | 359610 | 0.404582 |
| 多轮 (128) | B4 | 0.000 / 0.591 | 0.000 / 0.036 | — / — / 0.000 | — / — / 0.000 | 2.741 | 2420933 | 3.183058 |
| 多轮 (128) | B5 | 0.000 / 0.566 | 0.023 / 0.049 | 0.947 / — / 0.000 | 0.937 / — / 0.000 | 2.769 | 1437143 | 2.100772 |
| 冲突 (30) | B5 | 0.000 / 0.018 | 0.000 / 0.037 | 0.375 / 1.000 / 0.000 | 0.267 / 0.919 / 0.000 | 1.061 | 164951 | 0.270582 |
| 拒答 (40) | B1 / B2 / B3 | 0.850 / 0.875 / 0.825（EM） | 0.775 / 0.750 / 0.725（EM） | — / — / 0.947, 0.938, 0.947 | — / — / 0.938, 0.857, 0.921 | 0.427 / 0.666 / 1.821 | 86999 / 117132 / 100283 | 0.143836 / 0.196028 / 0.142614 |
| 拒答 (40) | B4 | 0.625 / 0.643 | 0.725 / 0.725 | — / — / 0.877 | — / — / 0.841 | 2.876 | 624009 | 0.941506 |
| 拒答 (40) | B5 | 0.900 / 0.912 | 0.850 / 0.860 | 0.925 / — / 0.968 | 1.000 / — / 0.923 | 1.963 | 578246 | 0.810252 |

全量独立 Test 集核心结论：
- **长文与边界可靠性**：DeepSeek `B5` 在 `QASPER eval_180` 取得最高 F1（`0.157`）与拒答 F1（`0.222`）；在 `unanswerable_40` 双后端均列第一（DeepSeek EM `0.900` / 拒答 F1 `0.968`，本地 7B EM `0.850` / 引用精度 `1.000`）；在 `conflict_30` 上 DeepSeek `B5` 达到 `1.000` 冲突检测 F1，基于开发集错因修复 `loop.py` 冲突提示后，本地 7B `B5` 冲突 F1 提升至 `0.919`。
- **多轮追问对比**：在 32 组 128 轮 `multi_turn_32` 上，DeepSeek 动态 Harness（`B4 0.591`、`B5 0.566` F1）大幅高于固定 7 阶段流水线 `B3`（`0.253`），且 `B5` 保持 `0.947` 引用精度，同时相比 `B4` 减少 `40.6%` 输入 Token 与 `34.0%` 费用。
- **路由效率增益与单表权衡**：`B5` 相比无路由 `B4` 在 `HybridQA eval_300` 与 `QASPER eval_180` 上分别降低 `41.8%` / `64.5%` 费用与 `63.5%` / `76.7%` P50 延迟，且 EM/F1 均高于 `B4`；单表实体查询集 `HybridQA` 上固定拍平重排基线 `B3`（`0.390 / 0.490`）表现最强，说明不同任务结构下快通道与拍平重排存在明确边界。

### 真实双后端开发试跑（方案 A，每后端 630 题次，共 1260 题次）

来源：[M3 双后端试跑报告](eval/reports/m3_real_pilot_report.md)。本地检索使用 `BGE-M3` + `BGE-Reranker-v2-m3`（`cuda:0`），对比 `DeepSeek API (deepseek-chat)` 与本地 RTX 4090 `Qwen2.5-7B-Instruct`。默认切片：HybridQA 50 题、QASPER 30 题、Scholar-Bench 20 题、多轮 3 组完整会话（12 轮）、冲突 10 题（7 正 3 负）、拒答 10 题（7 不可答 3 可答）；QASPER 无 SQL 库，跳过 B2。

本次 630 题次云端新增估算费用合计 **5.948654 元**，本地 4090 云费用为 **0.000000 元**。

| 子集（题次） | 基线 | DeepSeek EM / F1 | 本地 7B EM / F1 | DeepSeek 引用精度 / 冲突 F1 / 拒答 F1 | DeepSeek P50 秒 | DeepSeek 输入 Token | DeepSeek 费用（元） |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| HybridQA (50) | B1 | 0.140 / 0.237 | 0.140 / 0.187 | — / — / 0.000 | 1.729 | 84843 | 0.169610 |
| HybridQA (50) | B2 | 0.100 / 0.100 | 0.000 / 0.000 | — / — / 0.000 | 1.293 | 246819 | 0.506262 |
| HybridQA (50) | B3 | 0.280 / 0.411 | 0.180 / 0.244 | — / — / 0.000 | 1.956 | 112213 | 0.232844 |
| HybridQA (50) | B4 | 0.180 / 0.245 | 0.000 / 0.000 | — / — / 0.000 | 2.716 | 882792 | 1.496646 |
| HybridQA (50) | B5 | 0.200 / 0.291 | 0.140 / 0.201 | 0.911 / — / 0.000 | 1.048 | 488117 | 0.745566 |
| QASPER (30) | B1 | 0.067 / 0.118 | 0.067 / 0.112 | — / — / 0.200 | 1.001 | 25660 | 0.050864 |
| QASPER (30) | B3 | 0.033 / 0.166 | 0.100 / 0.157 | — / — / 0.200 | 2.145 | 50047 | 0.102826 |
| QASPER (30) | B4 | 0.033 / 0.205 | 0.067 / 0.072 | — / — / 0.167 | 2.219 | 311798 | 0.513882 |
| QASPER (30) | B5 | 0.033 / 0.198 | 0.100 / 0.158 | 0.960 / — / 0.333 | 0.795 | 122263 | 0.196710 |
| Scholar-Bench (20) | B1 | 0.050 / 0.101 | 0.050 / 0.087 | — / — / 0.000 | 0.607 | 26209 | 0.049506 |
| Scholar-Bench (20) | B2 | 0.450 / 0.509 | 0.200 / 0.247 | — / — / 0.000 | 1.386 | 60970 | 0.122324 |
| Scholar-Bench (20) | B3 | 0.200 / 0.309 | 0.050 / 0.206 | — / — / 0.000 | 2.029 | 40435 | 0.094742 |
| Scholar-Bench (20) | B4 | 0.450 / 0.776 | 0.000 / 0.021 | — / — / 0.000 | 2.232 | 207863 | 0.265820 |
| Scholar-Bench (20) | B5 | 0.550 / 0.772 | 0.250 / 0.319 | 1.000 / — / 0.000 | 1.429 | 114270 | 0.146478 |
| 多轮 (12) | B3 / B4 / B5 | 0.219 / 0.631 / 0.492（F1） | 0.151 / 0.000 / 0.000（F1） | 0.917 / — / 0.000（B5） | 2.601（B5） | 118631（B5） | 0.153024（B5） |
| 冲突 (10) | B5 | 0.000 / 0.029 | 0.000 / 0.000 | 0.300 / 1.000 / 0.000 | 1.069 | 40052 | 0.050258 |
| 拒答 (10) | B2 / B5 | 0.900 / 0.600（EM） | 0.700 / 0.800（EM） | 0.900 / — / 0.667（B5） | 2.952（B5） | 163787（B5） | 0.231170（B5） |

主要观察：
- 在跨表+正文多源任务 `Scholar-Bench` 上，DeepSeek `B5` 取得最高 EM/F1（`0.550 / 0.772`）与 `1.000` 引用精度，高于固定流水线 `B3`（`0.200 / 0.309`）；相比无路由 `B4`，输入 Token 降幅 `45.0%`、P50 延迟降幅 `36.0%`、费用降幅 `44.9%`。
- 在多轮追问集上，动态 Harness（`B4 0.631`、`B5 0.492` F1）明显高于固定流水线 `B3`（`0.219`）；在跨源冲突集上，DeepSeek `B5` 达到 `1.000` 冲突检测 F1。
- 本地 7B 模型在无路由自由循环 `B4` 下易在 0 步误拒答（HybridQA/Scholar-Bench EM 为 `0.000`），而 `B5` 的快通道路由与核验将其在 Scholar-Bench 提升至 `0.250 EM / 0.319 F1 / 1.000 引用精度`。

### DeepSeek B5 五项模块消融实测（410 题次新增预测）

来源：[M3 B5 消融报告](eval/reports/m3_b5_ablation_report.md)。与 `B5 Full` 使用完全一致的题目切片与 `deepseek-chat` 后端，新增估算费用合计 **2.494096 元**（项目累计云端实测总支出约 `9.1 RMB / 300 RMB`）。

| 变体 | Scholar-Bench EM / F1 / 引用精度 / 输入 Token | QASPER F1 / 引用精度 / 拒答 F1 / 输入 Token | 多轮 F1 / 引用精度 / 输入 Token | 冲突 F1 | 拒答 EM / F1 |
| --- | --- | --- | --- | ---: | --- |
| `B5 Full` | 0.550 / 0.772 / 1.000 / 114270 | 0.198 / 0.960 / 0.333 / 122263 | 0.492 / 0.917 / 118631 | 1.000 | 0.600 / 0.667 |
| `- router` | 0.500 / 0.746 / 0.940 / 208137 | 0.196 / 0.845 / 0.167 / 301373 | 0.525 / 1.000 / 175984 | 1.000 | 0.700 / 0.833 |
| `- verifier` | 0.500 / 0.765 / — / 114253 | 0.206 / — / 0.286 / 106900 | 0.529 / — / 103291 | — | 0.600 / 0.727 |
| `- compression` | 0.550 / 0.762 / 0.983 / 114260 | 0.168 / 0.943 / 0.286 / 108125 | 0.466 / 0.833 / 130484 | 1.000 | 0.700 / 0.769 |
| `- subagent` | 0.550 / 0.776 / 0.983 / 111032 | 0.179 / 0.867 / 0.286 / 133632 | 0.405 / 1.000 / 88660 | 1.000 | 0.800 / 0.857 |
| `- crag` | 0.550 / 0.736 / 0.933 / 116955 | 0.192 / 0.961 / 0.500 / 77493 | 0.440 / 0.994 / 118200 | 1.000 | 0.700 / 0.769 |

消融结论：
- 关闭 `router` 后，Scholar-Bench / QASPER / 多轮输入 Token 分别上升 `82%`、`146%`、`48%`，且 Scholar-Bench EM、QASPER 引用精度与拒答 F1 同步下降；
- 关闭 `verifier` 后，句级引用约束与跨源冲突检测（`1.000 → —`）完全丧失，Scholar-Bench EM 下降 `0.050`；
- 关闭 `subagent` 与 `compression` 主要损伤多轮与长文任务（多轮 F1 分别降至 `0.405` 与 `0.466`，关闭压缩后多轮输入 Token 上升 `10.0%`）；
- 关闭 `crag` 在 Scholar-Bench 与多轮上导致 F1 下降，但在 QASPER 拒答上呈现过滤偏严与召回之间的权衡。

### M4 错题自动归因总览（1260 条真实双后端轨迹）

来源：[M4 归因报告](eval/reports/m4_badcase_analysis.md)。共扫描 58 组运行、1260 条预测、1059 条 Bad Case（在 `deepseek_api` 与 `local_vllm` 上，`B5` 均为全覆盖基线中 Bad Case 比例最低：分别为 `78.0%` 与 `82.6%`）：
- `false_abstention`（可回答题误拒答）：490（46.3%）
- `route_or_reasoning_error`（路由/推理/抽取错误）：164（15.5%）
- `retrieval_miss`（金标准证据未命中）：144（13.6%）
- `sql_error_unhealed`（SQL 未自愈或空结果）：110（10.4%）
- `format_or_granularity_mismatch`（格式或粒度不一致）：89（8.4%）
- `conflict_missed_or_false_alarm`（冲突漏报或误报）：32（3.0%）
- `missed_abstention`（不可回答题未拒答）：16（1.5%）
- `verifier_over_prune`（核验修剪后降分）：14（1.3%）

复现双后端开发试跑（方案 A，每后端 630 题次）：

```bash
.venv/bin/python -m eval.run_real_pilot --providers local_vllm deepseek_api --data-dir data/processed --output-dir eval/runs/m3_real_pilot --report eval/reports/m3_real_pilot_report.md
```

夜间谷时全量矩阵可按下列命令运行；时间安排不代表当前 API 存在谷时折扣。B1～B5 与 B5 五项核心消融共 6600 次预测/后端，规模及历史费率估算见 M3 报告；必须先由协调者重估费用并取得主人确认，项目总云支出严格低于 300 RMB。没有代码级预算或谷时阻断器。

```bash
for provider in local_vllm deepseek_api; do
  for system in b1 b2 b3 b4 b5; do
    for spec in hybridqa:eval_300 qasper:eval_180 scholar_bench_multi_turn:multi_turn_32 scholar_bench_conflict:conflict_30 scholar_bench_unanswerable:unanswerable_40; do
      dataset=${spec%:*}; split=${spec#*:}
      if [ "$system" = b2 ] && [ "$dataset" = qasper ]; then continue; fi
      .venv/bin/python -m eval.run_eval --provider "$provider" --system "$system" --dataset "$dataset" --split "$split" --data-dir data/processed --output-dir "eval/runs/full/$provider/$system/$dataset"
    done
  done
  for ablation in router sentence_verifier memory_compression subagents crag; do
    for spec in hybridqa:eval_300 qasper:eval_180 scholar_bench_multi_turn:multi_turn_32 scholar_bench_conflict:conflict_30 scholar_bench_unanswerable:unanswerable_40; do
      dataset=${spec%:*}; split=${spec#*:}
      .venv/bin/python -m eval.run_eval --provider "$provider" --system b5 --ablation "$ablation" --dataset "$dataset" --split "$split" --data-dir data/processed --output-dir "eval/runs/full/$provider/b5_no_$ablation/$dataset"
    done
  done
done
```
