# Qwen4 与 Flash-Next 在 Ascend A3 上的性能优化

这里收录 `perf/qwen4-flash-next-a3-limit` 分支的 7 项优化、5 份报告和 6 份测试结果。代码范围为 `d74134525..af5ca677c`，覆盖 Qwen3.8-Flash-Next 和 Qwen4-35B-A3B 的 W4A8 部署。下面的数字来自归档的 A3 实验。

## 从哪里开始

| 阅读目的 | 资料和用途 |
| --- | --- |
| 快速了解结果 | 下载[综合汇报](reports/qwen4-flash-ascend-optimization-report.html)后用浏览器打开。16 页幻灯片内嵌图表，可通过方向键或目录翻页。第 4 页列出七项优化，第 5 页分析 C2 和 C6。 |
| 查实现与实验设置 | [双模型集成报告](reports/VLLM_INTEGRATION_REPORT.md)把提交映射到源码，比较 Flash-Next 混部和预填充、解码分离（PD 分离）的性能，并记录未采用的方案。 |
| 查 35B 的性能演进 | [35B 专项报告](reports/QWEN4_35B_VLLM_REPORT.md)补充 TP4 各阶段的实测结果、算子耗时和部署参数。 |
| 核对指标与结论 | [评审记录](reports/REPORT_REVIEW.md)针对较早的 17 页汇报稿，页码和部分结论已经变化。附录将 HTTP 服务实测与独立引擎估算分开列出，便于核对吞吐口径。 |
| 规划 A2 验证 | [A2 迁移说明](reports/A2_MIGRATION_HANDOVER.md)逐项分析核数、通信和算子适配，列出建议的对照实验。A2 的性能预期仍需实机验证。 |

## 七项优化与代码版本

| 编号 | 提交 | 改动 |
| --- | --- | --- |
| C1 | `251bdc61c` | 在 GDN 和 PLE 层内保存预填充检查点，减少重计算，修正 QSA 环形缓存与静态编译处理。 |
| C2 | `2f88b7497` | A3 预填充在 `EP <= top_k` 时选择 AllGather，支持 W4A8 通信前量化并保留静态 EPLB 连续权重。 |
| C3 | `46915dd9b` | 优化 CPU UVA 上的 PLE 查表、跨层异步预取和分块卷积。 |
| C4 | `4404b9bc5` | 单请求预填充时，按 Zig-Zag 顺序在 TP 各个进程间分摊 LightningIndexerV2 查询。 |
| C5 | `aa32a0a0c` | 优化 QSA、MRoPE、GBSA 输入准备及 HC 合并的 Triton 内核。 |
| C6 | `99c73d8df` | 消除 MTP 隐藏状态缓冲区的整块拷贝，让序列并行的 MMRS 算子在运行时选择融合路径。 |
| C7 | `af5ca677c` | 为 W4A8 MoE 提供可选的 AscendC SwiGLU 与动态量化融合内核。 |

在仓库根目录运行以下命令可按顺序查看这 7 个提交。查看某项改动时，将示例中的提交号换成表中对应的值。

```bash
git log --reverse --oneline d74134525..af5ca677c
git show --stat 2f88b7497
```

## 混部性能对照

两组实验均开启静态核，采用 MTP 3。首字延迟（TTFT）取 3 轮中位数。解码使用批大小 16，输入 1,024、输出 512 个 token，稳态吞吐和每个输出 token 的耗时（TPOT）取 3 轮均值。

| 模型及原始记录 | 实测 `git_rev` | 8K TTFT (ms) | 16K TTFT (ms) | 128K 高命中 TTFT (ms) | 稳态吞吐 (token/s) | TPOT (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Flash-Next TP8](benchmarks/flash/final_reorg_c7_flash_tp8_sk1.json) | `cb2d78b46` | 355.6 | 623.0 | 674.6 | 1,307.3 | 12.30 |
| [35B TP4](benchmarks/35b/final_reorg_c7_35b_tp4_sk1.json) | `af5ca677c` | 310.2 | 548.8 | 532.0 | 1,500.1 | 10.76 |

在 JSON 的 `scenarios` 下，读取各预填充场景的 `ttft_median_s` 并乘以 1,000。解码列分别取 `decode_bs16.steady_state_bs16_tok_s_mean` 和 `decode_bs16.per_req_tpot_mean_ms`。比较端到端吞吐时请在两侧统一使用 `aggregate_output_tok_s_mean`。

Flash-Next 混部数据早于 C7 的最终版本。双模型集成报告第 1.1 节记录了两版之间的 MMRS 设备判断差异。35B 的官方基线使用 2 个 die，表中结果使用 4 个 die。评估代码收益时应优先参考相同硬件和部署配置的对照。C7 的独立端到端收益仍需在相同配置下开关该内核进行验证。

## Flash-Next 的 PD 分离实验

双模型集成报告第 1.2 节将以下结果归入 `af5ca677c` 的 16 个 die 部署，预填充使用 4 组各 2 个 die，解码使用 8 个 die。四份 JSON 本身均未记录 `git_rev`。

- [并发扫描](benchmarks/flash_pd/pd_concurrency_tpot20.json)记录 16K 和 128K 高命中两类请求。并发 192 时，两组的 `overall_output_tps` 分别为 2,652.1 和 2,590.2 token/s，`tpot_ms_p90` 分别为 19.68 和 16.28 ms。
- [饱和测试](benchmarks/flash_pd/pd_tpot20_saturation.json)包含单独的预填充计时和 4K 输出压力测试。部分并发点的 TPOT 超过 20 ms，比较时需同时检查分位数和输出长度。
- [批大小 16 的解码测试](benchmarks/flash_pd/pd_decode_bs16.json)提供固定批次下的吞吐和 TPOT，可与混部的同名字段对照。
- [精度抽检](benchmarks/flash_pd/accuracy.json)记录 5 条短提示的首 token 匹配和文本前缀长度。这里及混部记录中的 `5/5` 仅表示首 token 文本匹配，完整生成结果和业务准确率仍需单独验证。

原始报告还讨论了历史实验、独立引擎和硬件时间线。本目录仅收录上面列出的 6 份 JSON。报告中的复现实验依赖外部脚本、EPLB 配置、权重及 NPU 环境，重新分析硬件时间线还需原始 Profiling 文件。
