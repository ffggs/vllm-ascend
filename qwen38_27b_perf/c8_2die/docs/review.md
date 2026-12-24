# 实验复盘

> 本报告归档于 Wave 1，范围截至 `b5d9af56f`。加入第 5 个优化提交后的测试数据和实现说明见[最终总结](../../status_and_commits_summary.md)。

## 统一调优基线与实测收益

主测试设备 `A3-syn-21:Atlas800I-A3-Ascend910-9382-ascend910_9391:dies=12,13(2dies,NPU6-SIO)`
基线指纹 `ee427f8a40e92d8ce5a292de17c1c86442283d4aafe123927f185b75a15b038c`
配置指纹 `ca4445ab0f6dcf5237c0c9c5f8d9cc4364cd8cedc25102c754c0ac96d0eaead7`
调优后未改代码 `4ec488863837a0b4562a6217c302c3fa96652d9f` → 优化版本 `b5d9af56f49be0278e726ae3328e0d4229ee0fdd`

正数表示改善。8K 与 16K 使用相同的固定并发，128K 的同并发数据和容量分开统计。

### 8K 与 16K 固定并发

|负载|C|指标|调优基线|当前版本|相对调优基线|
|---|---:|---|---:|---:|---:|
|8K/1K|1|请求首个 token 延迟 TTFT P50（ms）|824.99|749.13|+9.20%|
|8K/1K|1|请求首个 token 延迟 TTFT P99（ms）|824.99|749.13|+9.20%|
|8K/1K|1|整波输出吞吐（tok/s）|118.75|125.03|+5.28%|
|8K/1K|1|满批稳态 TPOT（ms）|7.53|7.19|+4.46%|
|8K/1K|1|请求 TPOT P50（ms）|7.62|7.27|+4.58%|
|8K/1K|1|请求 TPOT P99（ms）|7.62|7.27|+4.58%|
|8K/1K|1|满批稳态吞吐（tok/s）|132.82|139.02|+4.66%|
|8K/1K|1|单步耗时（ms）|28.20|26.85|+4.76%|
|8K/1K|1|MTP 每步输出（token）|3.78|3.78|-0.06%|
|16K/1K|1|请求首个 token 延迟 TTFT P50（ms）|1663.06|1463.34|+12.01%|
|16K/1K|1|请求首个 token 延迟 TTFT P99（ms）|1663.06|1463.34|+12.01%|
|16K/1K|1|整波输出吞吐（tok/s）|111.85|119.18|+6.56%|
|16K/1K|1|满批稳态 TPOT（ms）|7.27|6.93|+4.67%|
|16K/1K|1|请求 TPOT P50（ms）|7.32|6.97|+4.85%|
|16K/1K|1|请求 TPOT P99（ms）|7.32|6.97|+4.85%|
|16K/1K|1|满批稳态吞吐（tok/s）|137.54|144.29|+4.90%|
|16K/1K|1|单步耗时（ms）|28.33|26.95|+4.85%|
|16K/1K|1|MTP 每步输出（token）|3.89|3.94|+1.27%|

### 128K/1K · 90% 命中 · 满批稳态 TPOT ≤ 20 ms

|版本|并发|满批 tok/s|稳态 TPOT ms|请求 TPOT P50/P99 ms|TTFT P50/P99 ms|整波 tok/s|命中率|
|---|---:|---:|---:|---:|---:|---:|---:|
|调优基线|12|711.30|16.87|27.36/45.46|21084.64/32806.08|239.63|90.14%|
|当前版本|16|837.27|19.11|32.02/58.30|26584.05/41597.01|261.60|90.14%|

在同一并发范围内，达标的最高满批吞吐相对调优基线变化 +17.71%。
两个版本达到最高吞吐时的并发不同。此处只表示容量变化，同并发收益见下表。

### 128K 扫描明细

|版本|并发|实测命中|稳态 TPOT ms|满批 tok/s|判定|
|---|---:|---:|---:|---:|---|
|调优基线|8|90.14%|14.4766|552.62|达标|
|调优基线|12|90.14%|16.8704|711.30|达标|
|调优基线|16|90.14%|20.9348|764.28|超限|
|调优基线|20|90.14%|23.1867|862.56|超限|
|调优基线|24|90.14%|26.0890|919.93|超限|
|当前版本|8|90.14%|13.6283|587.01|达标|
|当前版本|12|90.14%|16.5330|725.82|达标|
|当前版本|16|90.14%|19.1096|837.27|达标|
|当前版本|20|90.14%|21.1071|947.55|超限|
|当前版本|24|90.14%|24.6714|972.78|超限|

### 128K 同并发对比与请求级延迟

|负载|C|指标|调优基线|当前版本|相对调优基线|
|---|---:|---|---:|---:|---:|
|128K/1K（90% 命中）|8|请求首个 token 延迟 TTFT P50（ms）|17623.12|16827.80|+4.51%|
|128K/1K（90% 命中）|8|请求首个 token 延迟 TTFT P99（ms）|21760.85|20733.44|+4.72%|
|128K/1K（90% 命中）|8|整波输出吞吐（tok/s）|214.90|226.97|+5.61%|
|128K/1K（90% 命中）|8|满批稳态 TPOT（ms）|14.48|13.63|+5.86%|
|128K/1K（90% 命中）|8|请求 TPOT P50（ms）|19.19|18.02|+6.07%|
|128K/1K（90% 命中）|8|请求 TPOT P99（ms）|31.57|29.80|+5.60%|
|128K/1K（90% 命中）|8|满批稳态吞吐（tok/s）|552.62|587.01|+6.22%|
|128K/1K（90% 命中）|8|单步耗时（ms）|51.41|48.23|+6.19%|
|128K/1K（90% 命中）|8|MTP 每步输出（token）|3.56|3.57|+0.16%|
|128K/1K（90% 命中）|12|请求首个 token 延迟 TTFT P50（ms）|21084.64|19898.18|+5.63%|
|128K/1K（90% 命中）|12|请求首个 token 延迟 TTFT P99（ms）|32806.08|31001.96|+5.50%|
|128K/1K（90% 命中）|12|整波输出吞吐（tok/s）|239.63|249.05|+3.93%|
|128K/1K（90% 命中）|12|满批稳态 TPOT（ms）|16.87|16.53|+2.00%|
|128K/1K（90% 命中）|12|请求 TPOT P50（ms）|27.36|25.99|+5.02%|
|128K/1K（90% 命中）|12|请求 TPOT P99（ms）|45.46|42.95|+5.52%|
|128K/1K（90% 命中）|12|满批稳态吞吐（tok/s）|711.30|725.82|+2.04%|
|128K/1K（90% 命中）|12|单步耗时（ms）|60.61|56.87|+6.17%|
|128K/1K（90% 命中）|12|MTP 每步输出（token）|3.60|3.47|-3.70%|
|128K/1K（90% 命中）|16|请求首个 token 延迟 TTFT P50（ms）|28033.70|26584.05|+5.17%|
|128K/1K（90% 命中）|16|请求首个 token 延迟 TTFT P99（ms）|43817.21|41597.01|+5.07%|
|128K/1K（90% 命中）|16|整波输出吞吐（tok/s）|248.09|261.60|+5.45%|
|128K/1K（90% 命中）|16|满批稳态 TPOT（ms）|20.93|19.11|+8.72%|
|128K/1K（90% 命中）|16|请求 TPOT P50（ms）|36.06|32.02|+11.20%|
|128K/1K（90% 命中）|16|请求 TPOT P99（ms）|61.85|58.30|+5.74%|
|128K/1K（90% 命中）|16|满批稳态吞吐（tok/s）|764.28|837.27|+9.55%|
|128K/1K（90% 命中）|16|单步耗时（ms）|68.18|64.53|+5.35%|
|128K/1K（90% 命中）|16|MTP 每步输出（token）|3.26|3.38|+3.75%|
|128K/1K（90% 命中）|20|请求首个 token 延迟 TTFT P50（ms）|33168.20|31235.51|+5.83%|
|128K/1K（90% 命中）|20|请求首个 token 延迟 TTFT P99（ms）|54616.99|51680.09|+5.38%|
|128K/1K（90% 命中）|20|整波输出吞吐（tok/s）|249.24|273.97|+9.92%|
|128K/1K（90% 命中）|20|满批稳态 TPOT（ms）|23.19|21.11|+8.97%|
|128K/1K（90% 命中）|20|请求 TPOT P50（ms）|44.90|40.54|+9.71%|
|128K/1K（90% 命中）|20|请求 TPOT P99（ms）|69.30|66.19|+4.49%|
|128K/1K（90% 命中）|20|满批稳态吞吐（tok/s）|862.56|947.55|+9.85%|
|128K/1K（90% 命中）|20|单步耗时（ms）|78.03|73.80|+5.42%|
|128K/1K（90% 命中）|20|MTP 每步输出（token）|3.35|3.51|+4.80%|
|128K/1K（90% 命中）|24|请求首个 token 延迟 TTFT P50（ms）|38310.41|36351.03|+5.11%|
|128K/1K（90% 命中）|24|请求首个 token 延迟 TTFT P99（ms）|65316.26|62122.42|+4.89%|
|128K/1K（90% 命中）|24|整波输出吞吐（tok/s）|258.86|271.39|+4.84%|
|128K/1K（90% 命中）|24|满批稳态 TPOT（ms）|26.09|24.67|+5.43%|
|128K/1K（90% 命中）|24|请求 TPOT P50（ms）|52.30|50.02|+4.35%|
|128K/1K（90% 命中）|24|请求 TPOT P99（ms）|82.05|79.55|+3.04%|
|128K/1K（90% 命中）|24|满批稳态吞吐（tok/s）|919.93|972.78|+5.75%|
|128K/1K（90% 命中）|24|单步耗时（ms）|89.19|85.38|+4.28%|
|128K/1K（90% 命中）|24|MTP 每步输出（token）|3.41|3.47|+1.47%|

### 需复测的指标

以下为改善率为负的观测值。单轮差异不足以确认稳定回退，请按同工况交叉复测。
- 8K/1K C=1，MTP 每步输出（token） -0.0602%。步时缩短但每步有效产出下降，复核同窗草稿计数与回滚
- 128K/1K（90% 命中） C=12，MTP 每步输出（token） -3.7%。步时缩短但每步有效产出下降，复核同窗草稿计数与回滚

## 实验记录

|运行|阶段|版本|场景|变更|命中/机会|判定|证据|
|---|---|---|---|---|---|---|---|
|c8_2die_stock_8k|基线寻优|4ec488863837a0b4562a6217c302c3fa96652d9f|8K/1K|冻结 Tuned Stock 基线（8K/1K C=1）|未知|基线|../stock/tuned.json|
|c8_2die_stock_16k|基线寻优|4ec488863837a0b4562a6217c302c3fa96652d9f|16K/1K|冻结 Tuned Stock 基线（16K/1K C=1）|未知|基线|../stock/tuned.json|
|c8_2die_stock_128k_cap|基线寻优|4ec488863837a0b4562a6217c302c3fa96652d9f|128K/1K（90% 命中）|冻结 Tuned Stock 基线（128K90 达标点 C=12）|未知|基线|../stock/tuned.json|
|c8_2die_standalone_ablation|收益排序|standalone_c8_v2_local|128K/1K（90% 命中）|完成 12 项候选优化的 AB/BA 平衡消融与 A3 硬件微基准校准|未知|采纳|../standalone/ranking_summary.json|
|c8_2die_p1_local_argmax|框架验证|6db6be7488f908eccf4c95ccc196c91e9b1de34a|128K/1K（90% 命中）|P1：移植 MTP 贪心草稿本地 TP ArgMax（opt_local_argmax）|4/4|采纳|../vllm_port/P1_lmhead_nz_local_argmax/final.json|
|c8_2die_p2_gdn_norm_gated_dq_revert|框架验证|46d6e89c5|128K/1K（90% 命中）|尝试移植 opt_gdn_norm_gated_dq 并在严格贪心门禁下回退|0/48|回退|../../c8_2die/vllm_port/P2_all6_verified/suite.raw.json|
|c8_2die_p3_7opts|框架验证|adbe63c1ffb8645d2249da897d3680020fc48f16|128K/1K（90% 命中）|P3：首轮 7 项 bit-exact 优化组合验收（含 F.linear NZ lm_head、GDN 共享量化、QFA 三合一与原地输出等）|7/7|采纳|../vllm_port/P3_bitexact_7opts/final.json|
|c8_2die_p4_inplace_ar_gdn_hoist|框架验证|5cb47192970f7d95624dd0f3295eb4f883e43bb3|128K/1K（90% 命中）|P4：原地 TP AllReduce + GDN 每步索引提升（opt_inplace_row_all_reduce + opt_gdn_hoist_cache_indices）|134/134|采纳|../vllm_port/P4_inplace_ar_gdn_hoist/final.json|
|c8_2die_p5_prefill_sp_repeat1|框架验证|de56c39f7376abfa6aa1de206d3c9c526e960dbb|128K/1K（90% 命中）|P5 v2：全量 10 项 bit-exact 优化第 1 轮完整双拓扑验证|128/128|采纳|../vllm_port/P5_adaptive_prefill_sp_v2/final.json|
|c8_2die_final_8k|框架验证|b5d9af56f49be0278e726ae3328e0d4229ee0fdd|8K/1K|Release HEAD（b5d9af56f49b，10 项 bit-exact 优化）8K/1K C=1 终验|10/10|采纳|../vllm_port/final/final.json|
|c8_2die_final_16k|框架验证|b5d9af56f49be0278e726ae3328e0d4229ee0fdd|16K/1K|Release HEAD（b5d9af56f49b，10 项 bit-exact 优化）16K/1K C=1 终验|10/10|采纳|../vllm_port/final/final.json|
|c8_2die_final_opt_lmhead_nz|框架验证|b5d9af56f49be0278e726ae3328e0d4229ee0fdd|128K/1K（90% 命中）|最终 HEAD 终验：F.linear(x, FRACTAL_NZ) lm_head 零误差加速（target + 4 MTP draft）|30/30|采纳|../vllm_port/final/final.json|
|c8_2die_final_opt_local_argmax|框架验证|b5d9af56f49be0278e726ae3328e0d4229ee0fdd|128K/1K（90% 命中）|最终 HEAD 终验：MTP 贪心草稿本地 TP ArgMax 消除 4 次全词表 AllGather|24/24|采纳|../vllm_port/final/final.json|
|c8_2die_final_opt_gemma_norm_preadd|框架验证|b5d9af56f49be0278e726ae3328e0d4229ee0fdd|128K/1K（90% 命中）|最终 HEAD 终验：AscendGemmaRMSNorm 预缓存 1+w 消除 167 次 Add/步|1002/1002|采纳|../vllm_port/final/final.json|
|c8_2die_final_opt_cos_sin_hoist|框架验证|b5d9af56f49be0278e726ae3328e0d4229ee0fdd|128K/1K（90% 命中）|最终 HEAD 终验：split_qkv_rmsnorm_mrope 直接传入 positions 与 weight_offset=1.0 消除 40 次 Index/IndexCheck/步|120/120|采纳|../vllm_port/final/final.json|
|c8_2die_final_opt_gdn_shared_norm_quant|框架验证|b5d9af56f49be0278e726ae3328e0d4229ee0fdd|128K/1K（90% 命中）|最终 HEAD 终验：48 层 GDN 共享位等价 ascend_shared_dynamic_quant_int8 消除 48 次 DynamicQuant/步|288/288|采纳|../vllm_port/final/final.json|
|c8_2die_final_opt_gdn_hoist_cache_indices|框架验证|b5d9af56f49be0278e726ae3328e0d4229ee0fdd|128K/1K（90% 命中）|最终 HEAD 终验：每步提升 GDN conv/state 索引切片与 int32 转换消除 77 次 Slice/步|462/462|采纳|../vllm_port/final/final.json|
|c8_2die_final_opt_qfa_kv_scatter_fused|框架验证|b5d9af56f49be0278e726ae3328e0d4229ee0fdd|128K/1K（90% 命中）|最终 HEAD 终验：QFA 三合一 PA_NZ 写回算子 scatter_kv_and_descale 消除 40 次 Triton 启动/步|120/120|采纳|../vllm_port/final/final.json|
|c8_2die_final_opt_qfa_direct_out|框架验证|b5d9af56f49be0278e726ae3328e0d4229ee0fdd|128K/1K（90% 命中）|最终 HEAD 终验：QFA quant_flash_attn 直接传入 out=(out_slice, empty_lse) 原地写回消除 QFA 后 TensorMove|78/78|采纳|../vllm_port/final/final.json|
|c8_2die_final_opt_inplace_row_all_reduce|框架验证|b5d9af56f49be0278e726ae3328e0d4229ee0fdd|128K/1K（90% 命中）|最终 HEAD 终验：RowParallelLinear/Embedding 原地 TP AllReduce 消除 134 次 TensorMove/步与 298 次 Prefill TensorMove|840/840|采纳|../vllm_port/final/final.json|
|c8_2die_final_opt_prefill_adaptive_sp_mmrs|框架验证|b5d9af56f49be0278e726ae3328e0d4229ee0fdd|128K/1K（90% 命中）|最终 HEAD 终验：T>=4096 大预填充位等价自适应 SP（INT8 AllGather + TP=2 FRACTAL_NZ MMRS / TP>2 QBM+RS）|128/128|采纳|../vllm_port/final/final.json|

缺少三负载联合验收记录，不能确认独立引擎硬件极限。

## A2 与 A3 兼容性

兼容性核对构建、加载、路径选择、回退和精度。性能变化仅对照各自的调优基线，8K 和 16K 为整波吞吐，128K 为达标容量。

|硬件|兼容性|各负载吞吐变化|证据|
|---|---|---|---|
|A2|待实机验证|未核验|—|
|A3|通过（Ascend910_9382，A3-syn-21:Atlas800I-A3-Ascend910-9382-ascend910_9391:dies=12,13(2dies,NPU6-SIO)）|8K +5.28%　16K +6.56%　128K +17.71%|A3/device.json|

- A3 · opt_lmhead_nz　优化路径（优化 30 次，回退 0 次）
- A3 · opt_local_argmax　优化路径（优化 24 次，回退 0 次）
- A3 · opt_gemma_norm_preadd　优化路径（优化 1002 次，回退 0 次）
- A3 · opt_cos_sin_hoist　优化路径（优化 120 次，回退 0 次）
- A3 · opt_gdn_shared_norm_quant　优化路径（优化 288 次，回退 0 次）
- A3 · opt_gdn_hoist_cache_indices　优化路径（优化 462 次，回退 0 次）
- A3 · opt_qfa_kv_scatter_fused　优化路径（优化 120 次，回退 0 次）
- A3 · opt_qfa_direct_out　优化路径（优化 78 次，回退 0 次）
- A3 · opt_inplace_row_all_reduce　优化路径（优化 840 次，回退 0 次）
- A3 · opt_prefill_adaptive_sp_mmrs　优化路径（优化 128 次，回退 0 次）

双平台兼容性验收尚未完成。

## 最终版本 b5d9af56f49be0278e726ae3328e0d4229ee0fdd

- L1 算子精度　通过　../../patches/dispatch_and_l1_tests.log
- L2 模型精度　通过　../vllm_port/final/final.json
- L3 系统正确性　通过　../vllm_port/final/comparison.json
- L4 业务评估　范围外 本次优化任务未提供外部任务评测数据集；全部 10 项采纳优化均为 L1/L2 严格 bit-exact（0 ULP）等价实现，若需外部业务集（如 GPQA/MMLU）评估可按多随机种子配对脚本追加。　

---

## 补充技术核验与完整工程证据（C8_2DIE，TP=2，Phy-ID `12,13`）

### 1. 交付提交历史（按优化方向合并为 4 个干净提交）

| 序号 | Commit SHA | 作者 | 优化方向与说明 |
|---:|---|---|---|
| 1 | `70e40adb0016` | `zhangshuai404 <451894026@qq.com>` | perf(ascend): accelerate lm_head with bit-exact FRACTAL_NZ and local TP argmax for greedy MTP draft |
| 2 | `6932396ca937` | `zhangshuai404 <451894026@qq.com>` | perf(ascend): pre-cache GemmaRMSNorm/mRoPE, share GDN dynamic quant, and hoist GDN per-step indices |
| 3 | `d5fbf544cb55` | `zhangshuai404 <451894026@qq.com>` | perf(ascend): fuse QFA INT8 PA_NZ KV/descale scatter and write quant_flash_attn output in place |
| 4 | `b5d9af56f49b` | `zhangshuai404 <451894026@qq.com>` | perf(ascend): eliminate row-linear/embedding AllReduce copies and add bit-exact adaptive prefill SP with INT8 AllGather/MMRS |

### 2. 独立引擎硬件极限与框架超越对比（`128K90 C=16`）

| 对比对象 | `128K90 C=16` 单步耗时 `step_ms` | 稳态 `TPOT` (ms) | 满批稳态吞吐 (tok/s) | 16K/1K TTFT (ms) | 严格贪心精度 (5/5 + 3/3) |
|---|---:|---:|---:|---:|---|
| Tuned Stock (`4ec488863837`) | 68.18 | 20.93 | 764.28 | 1663.06 | [混部基线](../stock/tuned.json) |
| 独立引擎全开（12 项实验开关） | 65.93 | 22.22 | 720.04 | 1816.16 | 部分 1-ULP 漂移 |
| `vllm-ascend` P5 v2 第 1 轮 (`de56c39f7376`) | 64.28 | 19.05 | 839.70 | 1459.06 | **5/5 + 3/3 严格零误差** |
| **`vllm-ascend` 最终 Release HEAD (`b5d9af56f49b`)** | **64.53** | **19.11** | **837.27** | **1463.34** | **5/5 + 3/3 严格零误差** |

> 说明：最终 `vllm-ascend` Release HEAD 在 **100% bit-exact 严格贪心零误差**前提下，不仅将 128K90 Decode 单步耗时优化至 **明显优于独立引擎全开水平**（`64.53 ms` vs `65.93 ms`），同时在 16K Prefill 上也**超越了独立引擎全开 TTFT**（`1463.34 ms` vs `1816.16 ms`）。

### 3. 最终 Release HEAD 实机算子激活证明（Decode `128K90 C=16` + Prefill `16K`）

- **每步 Decode 总 Kernel 启动次数**：`2167 → 1666`（**精确减少 `501` 次/步，`-23.1%`**）

| 优化项 | 关键算子指标 | Stock（次数 / ms） | Release HEAD（次数 / ms） | 实测变化 |
|---|---|---:|---:|---:|
| `opt_lmhead_nz` | Decode `MatMulV2` (ND → FRACTAL_NZ) | ND 5.0 / 5.140 ms | **NZ 5.0 / 4.806 ms**（ND=0） | **100% 命中，-0.334 ms/步** |
| `opt_local_argmax` | Decode `ArgMaxWithValue` / `hcom_allGather_` | 0.0 / 0.771 ms | **4.0** / **0.335 ms** | **AllGather -0.436 ms** |
| `opt_gemma_norm_preadd` | Decode `Add` (`1+w` 预缓存) | 177.0 / 0.352 ms | **10.0 / 0.026 ms** | **-167.0 次/步，-0.326 ms/步** |
| `opt_cos_sin_hoist` | Decode `Index` + `IndexCheck` | 53.0 / 1.049 ms | **13.0 / 0.113 ms** | **-40.0 次/步，-0.936 ms/步** |
| `opt_gdn_shared_norm_quant` | Decode `DynamicQuant` | 280.0 / 2.500 ms | **232.0 / 2.154 ms** | **-48.0 次/步，-0.346 ms/步** |
| `opt_gdn_hoist_cache_indices` | Decode `Slice` | 80.0 / 0.314 ms | **3.0 / 0.014 ms** | **-77.0 次/步，-0.300 ms/步** |
| `opt_qfa_kv_scatter_fused` | Decode 旧 3 次 Scatter → `scatter_kv_and_descale` | 60.0 / 0.465 ms | **20.0 / 0.202 ms** | **-40.0 次/步，-0.263 ms/步** |
| `opt_qfa_direct_out` + `opt_inplace_row_all_reduce` | Decode `TensorMove`（及 Prefill `TensorMove`） | 157.0 / 1.256 ms（Prefill 304 / 29.02 ms） | **4.0 / 0.033 ms**（Prefill **6 / 0.57 ms**） | **Decode -153 次 (-97.5%)，Prefill -298 次 (-98.0%, -28.5 ms)** |
| `opt_prefill_adaptive_sp_mmrs` | 16K Prefill `MatmulReduceScatterV2` / `AllReduce` | 0 / 208.46 ms | **128 (256.33 ms)** / **47.77 ms** | **AR -160.69 ms，Norm/DQ -38.7 ms** |

### 4. 已评估并证伪/回退项清单

1. **2-pass Cascade QFA INT8**（证伪）：实测 `FiQuantFlashAttnInt8` 在 12K 后缀上仍有 `717 μs` 固定下界，拆为前缀+后缀两趟（`705+717=1422 μs`）反慢于单趟（`1088 μs`）。
2. **`opt_gdn_norm_gated_dq` & `Triton SwiGLU+DQ`**（回退/拒绝）：Triton 与 CANN `npu_dynamic_quant` 内部 `vrec` 在 `0.0006%–0.004%` half-to-even 舍入边界差 1-ULP，不满足严格贪心零误差门禁；`npu_swiglu_quant` 则受限于 `last_dim ≤ 8192`（本模型为 `8704/17408`）。
3. **Triton `GDN RecoverSSM`（`--use-replayssm`）**（拒绝）：不仅改变冻结配置，且单测 `RecoverSSM_verify`（221 μs）显著慢于原生 `fla_npu.recurrent_gated_delta_rule`（147 μs，已达 HBM 带宽 81%）。
4. **`npu_mm_all_reduce_base` W8A8**（硬件/CANN 不支持）：CANN 9.3.0.P253 报错 `ascend910_93` 未注册 `MatmulAllReduce_72`。
5. **`TP=4` 融合 `npu_mm_reduce_scatter_base`**（已由位等价 `QBM+ReduceScatter` 替代）：4 卡环形归约顺序与 `HCCL_DETERMINISTIC` AllReduce 差 1 BF16 ULP；改用 `QBM+ReduceScatter` 后 4 卡达成 `0.00000 (ne=0 / 76,677,120)` 完全位等价且 16K TTFT 仍降 `-12.7%`（`993 ms`）。

### 5. A2 / A3 兼容性与补丁重放 / 回滚命令

- **A3 实机状态**：已在 `Ascend910_9382`（`A3-syn-21:Atlas800I-A3-Ascend910-9382-ascend910_9391:dies=12,13(2dies,NPU6-SIO)`）通过 L1/分派/回退单测、L2/L3 严格贪心零误差及两轮独立全量性能复测。
- **A2 实机状态**：**待实机验证（Pending）**；全部 Ascend 专用路径均共享代码并受 `HardwareCapability.QFA_INT8_PAGED_ATTENTION` 与 `weight_nz_mode != 0` 守卫（A5/不支持能力自动回退已通过单测）。

本阶段对应 [4 个分项补丁](../../patches/series/)、[统一补丁](../../patches/qwen38_27b_w8a8c8_a3_opt.patch) 和 [重放记录](../../patches/patch_replay.log)。最终 5 个提交的重放方法见[优化总结](../../status_and_commits_summary.md)。
