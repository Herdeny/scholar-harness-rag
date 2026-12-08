# Scholar-Harness-RAG

科研论文与 SQLite 实验指标的多源问答评测框架，提供 B1 稠密检索、B2 纯 SQL、B3 固定流水线、B4 动态 Harness 和 B5 完整系统。工程规格与验收标准见 [SPEC.md](SPEC.md)。

本次准备工作通过 412 项测试，并完成 RTX 4090 上的 Qwen bf16 生成、JSON 与原生工具调用烟测，详见 [M3 验收记录](eval/reports/m3_real_eval_prep_verification.md)。真实双后端质量评测尚未运行。

## 独立环境与测试

```bash
bash scripts/bootstrap_venv.sh
.venv/bin/pip install -e '.[dev,retrieval,data,local-server]'
.venv/bin/pytest -v
```

已有兼容依赖时，可在首次创建 `.venv` 前设置 `SCHOLAR_PYTHON` 指向已有解释器；脚本创建独立虚拟环境，只读复用其依赖，新增包仍安装在 `.venv`。不要向其他项目环境安装依赖。

`load_config()` 自动读取当前目录与仓库根目录的 `.env`，已导出的变量优先。支持普通 `KEY=VALUE`、成对引号、空行和整行注释；不执行变量插值或 shell 表达式。密钥仅保存在本地环境文件，禁止提交 Git。

## 本地 RTX 4090 生成服务

```bash
.venv/bin/python -m scripts.smoke_local_llm
.venv/bin/python scripts/serve_local_llm.py --model Qwen/Qwen2.5-7B-Instruct --host 127.0.0.1 --port 8000 --device cuda:0
```

烟测先检查可用磁盘超过 250 GiB，依次解析本地目录、HF 缓存、ModelScope、HF 镜像，并记录权重路径、bf16 加载时间、32 Token 生成时间、显存峰值和释放后的占用。证据默认写入忽略提交的 `eval/runs/m3_local_smoke.json`。可添加 `--check-api`，在同一次加载后额外验证真实模型的 JSON 对象与原生工具调用接口。

服务提供 `/health`、`/v1/models`、`/v1/chat/completions`，支持温度、输出长度、JSON 对象及 Qwen 原生工具调用。生成操作由线程锁串行执行，用量按实际输入和生成 Token 计数。JSON 模式用提示约束并校验输出；无效 JSON 返回 422。当前服务支持非流式请求。

统一客户端访问回环地址时会绕过系统代理，保证本地请求在本机直连。

## Plan A 开发试跑

启动本地生成服务并准备 `data/processed` 数据后运行：

```bash
.venv/bin/python -m eval.run_real_pilot --providers local_vllm --retrieval-device cuda:0
.venv/bin/python -m eval.run_real_pilot --providers mock --limit 1 --retrieval-device cpu --report eval/runs/mock_report.md
```

默认选择 HybridQA `dev_tune` 50 题、QASPER `dev_30` 30 题、Scholar-Bench `dev_smoke_20` 20 题，以及前三个完整多轮会话共 12 轮、冲突集 7 正 3 负、拒答集 7 不可答 3 可答。B1 至 B5 均运行，B2 跳过没有 SQL 库的 QASPER。`--limit` 限制每个普通子集题数；对多轮集表示完整会话数上限（最多三组）。

单张 24 GB 显卡上的 Qwen bf16 权重约 14–15 GB，BGE 编码与精排模型 fp16 权重约 2–3 GB；上下文、批量和缓存还会额外占用显存。可用 `--retrieval-device cpu` 将检索移至 CPU。两个后端共享一套检索权重，并用锁保护模型推理及索引初始化。

云端运行前，由协调者核对当前费率、估算人民币费用并向主人确认。配置中的费率是历史值，仅用于统计。本次准备工作不调用 DeepSeek API；确认后可执行以下双后端命令：

```bash
.venv/bin/python -m eval.run_real_pilot --providers local_vllm deepseek_api --parallel --retrieval-device cuda:0
```

省略 `--parallel` 即顺序执行。每题实时打印后端、基线、数据集、完成数、耗时、累计 Token 和人民币费用，切换任务及全部结束时显示汇总与报告路径；每个后端、基线和子集独立保存检查点，成功响应复用 `LLMDiskCache`。使用相同命令和输出目录即可续跑；更改切片或配置时选择新的 `--output-dir`。

中文对照报告默认写入 `eval/reports/m3_real_pilot_report.md`，每完成一格更新一次；原始预测、轨迹、运行清单和结构化汇总保存在 `eval/runs/m3_real_pilot`。未运行的后端明确标为“未运行”，mock 结果明确标为模拟结果，不能作为真实模型质量成绩。
