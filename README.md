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

### 双后端真实模型连通与费用校准

原始来源为本机报告 `/home/wzh/scholar-harness-rag/eval/reports/m3_real_pilot_check_v2.md`，对应检查点目录 `/home/wzh/scholar-harness-rag/eval/runs/m3_real_pilot_check_v2`；本仓库收录由该批轨迹生成的 [M4 归因报告](eval/reports/m4_badcase_analysis.md)。以下仅摘录 B5，各普通子集 `--limit 2`；多轮限制为两个完整会话，共 8 轮。两后端均已真实运行 B1～B5，QASPER 无 SQL 库，B2 不适用。

| 子集 | 每后端题次 | DeepSeek EM / F1 | 本地 Qwen EM / F1 | DeepSeek 新增费用（元） |
| --- | ---: | --- | --- | ---: |
| HybridQA | 2 | 0.500 / 0.500 | 0.500 / 0.500 | 0.010772 |
| QASPER | 2 | 0.000 / 0.257 | 0.000 / 0.000 | 0.010022 |
| Scholar-Bench | 2 | 1.000 / 1.000 | 1.000 / 1.000 | 0.012570 |
| 多轮 | 8 | 0.125 / 0.459 | 0.000 / 0.000 | 0.134834 |
| 冲突 | 2 | 0.000 / 0.036 | 0.000 / 0.000 | 0.014566 |
| 拒答 | 2 | 0.500 / 0.500 | 0.500 / 0.500 | 0.056710 |

本地各行云费用均为 0.000000 元；DeepSeek / 本地的 B5 冲突 F1 为 1.000 / 0.000，拒答 F1 为 1.000 / 0.667。费用是检查点累计新增费用，Token 保留缓存响应的原始用量，不能直接据此线性外推全量账单。该开发切片只用于连通与费用校准，完整方案 A 和正式全量质量实验尚未完成。

确认费率、预计人民币费用与项目累计余额后，可复现双后端小检查或完整方案 A（省略 `--limit`；每后端 630 题次）：

```bash
.venv/bin/python -m eval.run_real_pilot --providers local_vllm deepseek_api --parallel --limit 2 --data-dir data/processed --output-dir eval/runs/dual_check --report eval/runs/dual_check.md
.venv/bin/python -m eval.run_real_pilot --providers local_vllm deepseek_api --parallel --data-dir data/processed --output-dir eval/runs/plan_a --report eval/runs/plan_a.md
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
