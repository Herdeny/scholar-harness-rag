# M3 真实评测准备验收记录

日期：2026-12-08。此次工作云端 API 支出 **0.0 元**，没有调用 DeepSeek API。

## 实现与离线验证

- `.env` 支持当前目录和仓库根目录回退、成对引号、注释及空行，保留已导出变量。
- Transformers/FastAPI 本地服务支持健康检查、模型列表、真实 Token 用量、JSON 对象和 Qwen 原生工具调用；生成由线程锁串行保护。
- 双后端试跑覆盖 B1–B5 的 29 个有效基线/子集组合，B2 跳过 QASPER；可顺序或并发执行，检索模型和索引初始化使用锁共享。
- 默认切片为 50/30/20 道开发题、三个完整四轮会话、7:3 冲突和拒答切片；默认每个后端共 630 题次。
- 每题实时打印中文进度、耗时、累计 Token 和费用，切换任务与全部结束时显示汇总及报告路径。
- 全套验证命令：`bash scripts/bootstrap_venv.sh && .venv/bin/pytest -v`，结果 **412 passed，4 warnings，12.39 秒**。
- 21 个新增测试覆盖配置、工具解析、接口与并发锁、缓存/镜像回退、均衡切片、双后端编排、中文报告、终端直接运行及回环代理绕过，以及真实 SQLite/FAISS 的完整 29 格 mock 运行和无新增调用续跑。
- 警告来自已知 NVML 版本不匹配和多线程进程调用 fork；CUDA 与 GPU 检索测试均通过。

## RTX 4090 本地实测

实测命令：`.venv/bin/python -m scripts.smoke_local_llm --check-api`。

| 项目 | 实测结果 |
| --- | --- |
| 模型 | Qwen/Qwen2.5-7B-Instruct |
| 精确缓存路径 | `/home/herdeny/.cache/modelscope/models/Qwen--Qwen2.5-7B-Instruct/snapshots/master` |
| 下载来源 | ModelScope，分段下载并校验；权重保存在 Git 工作区之外 |
| GPU | NVIDIA GeForce RTX 4090 |
| 精度 / PyTorch / Transformers | bfloat16 / 2.6.0+cu126 / 4.57.6 |
| bf16 加载（含分词器及迁移到 GPU） | 1.310 秒 |
| 首轮生成 | 0.799 秒，输入 37 Token，生成 32 Token，上限 32 |
| 加载后已分配 / 预留显存 | 14.227 / 14.354 GiB |
| 全部接口烟测峰值已分配显存 | 14.277 GiB |
| 释放后已分配 / 预留显存 | 0 / 0 字节 |
| 原生工具调用 | `search_docs`，参数 `{"query": "RAG"}`；工具结果回传后的继续回答请求成功 |
| JSON 对象输出 | `{"status":"ok"}` |

32 Token 首轮回复：检索增强生成是一种通过结合检索和生成机制来提高文本生成质量的方法，它利用检索模型从候选句集中选择最合适的句子，同时使用

原始实测证据：本地 `eval/runs/m3_local_smoke.json`，按仓库规则忽略提交。

另通过真实 Uvicorn 进程在临时端口 18001 完成统一客户端 HTTP 联调：健康检查和生成接口均返回 200，输入 35 Token、输出 22 Token，新增费用 0 元；临时服务已关闭。回环地址请求已修复为绕过系统代理，并加入无效代理环境下的本地 HTTP 回归测试。原始证据位于忽略提交的 `eval/runs/m3_local_http/evidence.json`。

## 实评状态与后续操作

此次只完成离线流程验证与真实本地模型烟测，尚未运行真实双后端质量评测。[对照报告模板](m3_real_pilot_report.md) 如实标为未运行，不使用 mock 分数冒充模型成绩。

主人确认云端费用估算与当前费率后，可按 [README](../../README.md) 启动本地服务并运行 `eval.run_real_pilot`；使用相同参数和输出目录即可断点续跑。单卡显存不足时传入 `--retrieval-device cpu`。密钥、数据、权重和运行检查点均不进入提交。
