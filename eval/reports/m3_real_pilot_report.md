# M3 真实双后端开发试跑

当前状态：尚未运行真实评测，以下为待填写的对照模板。
开发切片用于调参与联调，不作为最终测试成绩。
默认规模：HybridQA 50 题、QASPER 30 题、Scholar-Bench 20 题；
边界集为前 3 个完整会话（12 轮）、冲突 7 正 3 负、拒答 7 不可答 3 可答。
默认每个后端共 630 题次；QASPER 跳过 B2。
检索设备：`cuda:0`。Token 保留缓存响应的原始用量；费用为检查点累计新增费用。
费率取自配置文件，云端运行前需人工确认费率与费用估算。

## hybridqa / dev_tune

| 基线 | 后端 | 题数 | EM | F1 | 引用精度 | 冲突 F1 | 拒答 F1 | P50/P95 秒 | 输入/输出 Token | 费用（元） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| B1 | DeepSeek API | 未运行 | — | — | — | — | — | — | — | — |
| B1 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 未运行 | — | — | — | — | — | — | — | — |
| B2 | DeepSeek API | 未运行 | — | — | — | — | — | — | — | — |
| B2 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 未运行 | — | — | — | — | — | — | — | — |
| B3 | DeepSeek API | 未运行 | — | — | — | — | — | — | — | — |
| B3 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 未运行 | — | — | — | — | — | — | — | — |
| B4 | DeepSeek API | 未运行 | — | — | — | — | — | — | — | — |
| B4 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 未运行 | — | — | — | — | — | — | — | — |
| B5 | DeepSeek API | 未运行 | — | — | — | — | — | — | — | — |
| B5 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 未运行 | — | — | — | — | — | — | — | — |

## qasper / dev_30

| 基线 | 后端 | 题数 | EM | F1 | 引用精度 | 冲突 F1 | 拒答 F1 | P50/P95 秒 | 输入/输出 Token | 费用（元） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| B1 | DeepSeek API | 未运行 | — | — | — | — | — | — | — | — |
| B1 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 未运行 | — | — | — | — | — | — | — | — |
| B2 | DeepSeek API | 不适用（无 SQL 库） | — | — | — | — | — | — | — | — |
| B2 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 不适用（无 SQL 库） | — | — | — | — | — | — | — | — |
| B3 | DeepSeek API | 未运行 | — | — | — | — | — | — | — | — |
| B3 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 未运行 | — | — | — | — | — | — | — | — |
| B4 | DeepSeek API | 未运行 | — | — | — | — | — | — | — | — |
| B4 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 未运行 | — | — | — | — | — | — | — | — |
| B5 | DeepSeek API | 未运行 | — | — | — | — | — | — | — | — |
| B5 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 未运行 | — | — | — | — | — | — | — | — |

## scholar_bench / dev_smoke_20

| 基线 | 后端 | 题数 | EM | F1 | 引用精度 | 冲突 F1 | 拒答 F1 | P50/P95 秒 | 输入/输出 Token | 费用（元） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| B1 | DeepSeek API | 未运行 | — | — | — | — | — | — | — | — |
| B1 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 未运行 | — | — | — | — | — | — | — | — |
| B2 | DeepSeek API | 未运行 | — | — | — | — | — | — | — | — |
| B2 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 未运行 | — | — | — | — | — | — | — | — |
| B3 | DeepSeek API | 未运行 | — | — | — | — | — | — | — | — |
| B3 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 未运行 | — | — | — | — | — | — | — | — |
| B4 | DeepSeek API | 未运行 | — | — | — | — | — | — | — | — |
| B4 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 未运行 | — | — | — | — | — | — | — | — |
| B5 | DeepSeek API | 未运行 | — | — | — | — | — | — | — | — |
| B5 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 未运行 | — | — | — | — | — | — | — | — |

## scholar_bench_multi_turn / multi_turn_32

| 基线 | 后端 | 题数 | EM | F1 | 引用精度 | 冲突 F1 | 拒答 F1 | P50/P95 秒 | 输入/输出 Token | 费用（元） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| B1 | DeepSeek API | 未运行 | — | — | — | — | — | — | — | — |
| B1 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 未运行 | — | — | — | — | — | — | — | — |
| B2 | DeepSeek API | 未运行 | — | — | — | — | — | — | — | — |
| B2 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 未运行 | — | — | — | — | — | — | — | — |
| B3 | DeepSeek API | 未运行 | — | — | — | — | — | — | — | — |
| B3 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 未运行 | — | — | — | — | — | — | — | — |
| B4 | DeepSeek API | 未运行 | — | — | — | — | — | — | — | — |
| B4 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 未运行 | — | — | — | — | — | — | — | — |
| B5 | DeepSeek API | 未运行 | — | — | — | — | — | — | — | — |
| B5 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 未运行 | — | — | — | — | — | — | — | — |

## scholar_bench_conflict / conflict_30

| 基线 | 后端 | 题数 | EM | F1 | 引用精度 | 冲突 F1 | 拒答 F1 | P50/P95 秒 | 输入/输出 Token | 费用（元） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| B1 | DeepSeek API | 未运行 | — | — | — | — | — | — | — | — |
| B1 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 未运行 | — | — | — | — | — | — | — | — |
| B2 | DeepSeek API | 未运行 | — | — | — | — | — | — | — | — |
| B2 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 未运行 | — | — | — | — | — | — | — | — |
| B3 | DeepSeek API | 未运行 | — | — | — | — | — | — | — | — |
| B3 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 未运行 | — | — | — | — | — | — | — | — |
| B4 | DeepSeek API | 未运行 | — | — | — | — | — | — | — | — |
| B4 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 未运行 | — | — | — | — | — | — | — | — |
| B5 | DeepSeek API | 未运行 | — | — | — | — | — | — | — | — |
| B5 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 未运行 | — | — | — | — | — | — | — | — |

## scholar_bench_unanswerable / unanswerable_40

| 基线 | 后端 | 题数 | EM | F1 | 引用精度 | 冲突 F1 | 拒答 F1 | P50/P95 秒 | 输入/输出 Token | 费用（元） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| B1 | DeepSeek API | 未运行 | — | — | — | — | — | — | — | — |
| B1 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 未运行 | — | — | — | — | — | — | — | — |
| B2 | DeepSeek API | 未运行 | — | — | — | — | — | — | — | — |
| B2 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 未运行 | — | — | — | — | — | — | — | — |
| B3 | DeepSeek API | 未运行 | — | — | — | — | — | — | — | — |
| B3 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 未运行 | — | — | — | — | — | — | — | — |
| B4 | DeepSeek API | 未运行 | — | — | — | — | — | — | — | — |
| B4 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 未运行 | — | — | — | — | — | — | — | — |
| B5 | DeepSeek API | 未运行 | — | — | — | — | — | — | — | — |
| B5 | 本地 RTX 4090 Qwen2.5-7B-Instruct | 未运行 | — | — | — | — | — | — | — | — |
