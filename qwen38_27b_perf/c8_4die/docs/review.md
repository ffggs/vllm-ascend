# 实验复盘

> 本报告归档于 Wave 1，范围截至 `b5d9af56f`。加入第 5 个优化提交后的测试数据和实现说明见[最终总结](../../status_and_commits_summary.md)。

## 统一调优基线与实测收益

主测试设备 `A3-syn-21:Atlas800I-A3-Ascend910-9382-ascend910_9391:dies=12,13,14,15(4dies,NPU6-SIO+NPU7-SIO,HCCS_SW)`
基线指纹 `d0a9e90a01c5e34750733de1f5c2082ab01f86c4879a8f8a440eeb16fe571a57`
配置指纹 `4f63ed53416d61ffc3a6b20a95f65e4fed88f9d73cc71cc88b791ed71d70eab1`
调优后未改代码 `4ec488863837a0b4562a6217c302c3fa96652d9f` → 优化版本 `b5d9af56f49be0278e726ae3328e0d4229ee0fdd`

正数表示改善。8K 与 16K 使用相同的固定并发，128K 的同并发数据和容量分开统计。

### 8K 与 16K 固定并发

|负载|C|指标|调优基线|当前版本|相对调优基线|
|---|---:|---|---:|---:|---:|
|8K/1K|1|请求首个 token 延迟 TTFT P50（ms）|615.65|554.97|+9.86%|
|8K/1K|1|请求首个 token 延迟 TTFT P99（ms）|615.65|554.97|+9.86%|
|8K/1K|1|整波输出吞吐（tok/s）|156.44|166.14|+6.20%|
|8K/1K|1|满批稳态 TPOT（ms）|5.64|5.33|+5.43%|
|8K/1K|1|请求 TPOT P50（ms）|5.80|5.48|+5.42%|
|8K/1K|1|请求 TPOT P99（ms）|5.80|5.48|+5.42%|
|8K/1K|1|满批稳态吞吐（tok/s）|177.30|187.48|+5.74%|
|8K/1K|1|单步耗时（ms）|21.51|20.31|+5.59%|
|8K/1K|1|MTP 每步输出（token）|3.81|3.79|-0.58%|
|16K/1K|1|请求首个 token 延迟 TTFT P50（ms）|1137.55|1003.13|+11.82%|
|16K/1K|1|请求首个 token 延迟 TTFT P99（ms）|1137.55|1003.13|+11.82%|
|16K/1K|1|整波输出吞吐（tok/s）|142.98|153.07|+7.06%|
|16K/1K|1|满批稳态 TPOT（ms）|5.83|5.52|+5.21%|
|16K/1K|1|请求 TPOT P50（ms）|5.89|5.56|+5.60%|
|16K/1K|1|请求 TPOT P99（ms）|5.89|5.56|+5.60%|
|16K/1K|1|满批稳态吞吐（tok/s）|171.64|181.07|+5.49%|
|16K/1K|1|单步耗时（ms）|21.61|20.42|+5.51%|
|16K/1K|1|MTP 每步输出（token）|3.69|3.71|+0.44%|

### 128K/1K · 90% 命中 · 满批稳态 TPOT ≤ 20 ms

|版本|并发|满批 tok/s|稳态 TPOT ms|请求 TPOT P50/P99 ms|TTFT P50/P99 ms|整波 tok/s|命中率|
|---|---:|---:|---:|---:|---:|---:|---:|
|调优基线|32|1601.50|19.98|38.75/66.08|26811.11/48512.12|452.71|90.14%|
|当前版本|32|1813.55|17.64|36.07/57.54|25104.16/45665.29|492.80|90.14%|

在同一并发范围内，达标的最高满批吞吐相对调优基线变化 +13.24%。

### 128K 扫描明细

|版本|并发|实测命中|稳态 TPOT ms|满批 tok/s|判定|
|---|---:|---:|---:|---:|---|
|调优基线|16|90.14%|13.5422|1181.49|达标|
|调优基线|24|90.14%|17.6099|1362.87|达标|
|调优基线|32|90.14%|19.9813|1601.50|达标|
|调优基线|40|90.14%|22.1322|1807.32|超限|
|调优基线|48|90.14%|26.9242|1782.78|超限|
|当前版本|16|90.14%|11.9088|1343.54|达标|
|当前版本|24|90.14%|15.1270|1586.57|达标|
|当前版本|32|90.14%|17.6449|1813.55|达标|
|当前版本|40|90.14%|21.3009|1877.85|超限|
|当前版本|48|90.14%|26.0035|1845.90|超限|

### 128K 同并发对比与请求级延迟

|负载|C|指标|调优基线|当前版本|相对调优基线|
|---|---:|---|---:|---:|---:|
|128K/1K（90% 命中）|16|请求首个 token 延迟 TTFT P50（ms）|15505.65|14652.05|+5.51%|
|128K/1K（90% 命中）|16|请求首个 token 延迟 TTFT P99（ms）|24197.90|22857.23|+5.54%|
|128K/1K（90% 命中）|16|整波输出吞吐（tok/s）|413.91|446.96|+7.98%|
|128K/1K（90% 命中）|16|满批稳态 TPOT（ms）|13.54|11.91|+12.06%|
|128K/1K（90% 命中）|16|请求 TPOT P50（ms）|20.74|19.65|+5.27%|
|128K/1K（90% 命中）|16|请求 TPOT P99（ms）|35.84|33.42|+6.75%|
|128K/1K（90% 命中）|16|满批稳态吞吐（tok/s）|1181.49|1343.54|+13.72%|
|128K/1K（90% 命中）|16|单步耗时（ms）|47.02|42.90|+8.76%|
|128K/1K（90% 命中）|16|MTP 每步输出（token）|3.51|3.61|+2.87%|
|128K/1K（90% 命中）|24|请求首个 token 延迟 TTFT P50（ms）|21106.39|19894.60|+5.74%|
|128K/1K（90% 命中）|24|请求首个 token 延迟 TTFT P99（ms）|36252.56|34193.12|+5.68%|
|128K/1K（90% 命中）|24|整波输出吞吐（tok/s）|429.96|479.82|+11.60%|
|128K/1K（90% 命中）|24|满批稳态 TPOT（ms）|17.61|15.13|+14.10%|
|128K/1K（90% 命中）|24|请求 TPOT P50（ms）|30.66|29.51|+3.74%|
|128K/1K（90% 命中）|24|请求 TPOT P99（ms）|50.81|46.99|+7.53%|
|128K/1K（90% 命中）|24|满批稳态吞吐（tok/s）|1362.87|1586.57|+16.41%|
|128K/1K（90% 命中）|24|单步耗时（ms）|59.24|54.86|+7.40%|
|128K/1K（90% 命中）|24|MTP 每步输出（token）|3.36|3.64|+8.20%|
|128K/1K（90% 命中）|32|请求首个 token 延迟 TTFT P50（ms）|26811.11|25104.16|+6.37%|
|128K/1K（90% 命中）|32|请求首个 token 延迟 TTFT P99（ms）|48512.12|45665.29|+5.87%|
|128K/1K（90% 命中）|32|整波输出吞吐（tok/s）|452.71|492.80|+8.86%|
|128K/1K（90% 命中）|32|满批稳态 TPOT（ms）|19.98|17.64|+11.69%|
|128K/1K（90% 命中）|32|请求 TPOT P50（ms）|38.75|36.07|+6.91%|
|128K/1K（90% 命中）|32|请求 TPOT P99（ms）|66.08|57.54|+12.93%|
|128K/1K（90% 命中）|32|满批稳态吞吐（tok/s）|1601.50|1813.55|+13.24%|
|128K/1K（90% 命中）|32|单步耗时（ms）|67.67|63.50|+6.17%|
|128K/1K（90% 命中）|32|MTP 每步输出（token）|3.39|3.61|+6.51%|
|128K/1K（90% 命中）|40|请求首个 token 延迟 TTFT P50（ms）|33175.55|31501.25|+5.05%|
|128K/1K（90% 命中）|40|请求首个 token 延迟 TTFT P99（ms）|60653.03|57519.66|+5.17%|
|128K/1K（90% 命中）|40|整波输出吞吐（tok/s）|478.84|500.08|+4.44%|
|128K/1K（90% 命中）|40|满批稳态 TPOT（ms）|22.13|21.30|+3.76%|
|128K/1K（90% 命中）|40|请求 TPOT P50（ms）|46.74|44.57|+4.64%|
|128K/1K（90% 命中）|40|请求 TPOT P99（ms）|78.86|75.11|+4.75%|
|128K/1K（90% 命中）|40|满批稳态吞吐（tok/s）|1807.32|1877.85|+3.90%|
|128K/1K（90% 命中）|40|单步耗时（ms）|79.04|74.04|+6.33%|
|128K/1K（90% 命中）|40|MTP 每步输出（token）|3.57|3.49|-2.23%|
|128K/1K（90% 命中）|48|请求首个 token 延迟 TTFT P50（ms）|39747.63|37630.29|+5.33%|
|128K/1K（90% 命中）|48|请求首个 token 延迟 TTFT P99（ms）|72973.48|69070.28|+5.35%|
|128K/1K（90% 命中）|48|整波输出吞吐（tok/s）|477.53|503.99|+5.54%|
|128K/1K（90% 命中）|48|满批稳态 TPOT（ms）|26.92|26.00|+3.42%|
|128K/1K（90% 命中）|48|请求 TPOT P50（ms）|57.82|55.64|+3.77%|
|128K/1K（90% 命中）|48|请求 TPOT P99（ms）|93.66|88.66|+5.33%|
|128K/1K（90% 命中）|48|满批稳态吞吐（tok/s）|1782.78|1845.90|+3.54%|
|128K/1K（90% 命中）|48|单步耗时（ms）|96.08|91.61|+4.66%|
|128K/1K（90% 命中）|48|MTP 每步输出（token）|3.57|3.52|-1.41%|

### 需复测的指标

以下为改善率为负的观测值。单轮差异不足以确认稳定回退，请按同工况交叉复测。
- 8K/1K C=1，MTP 每步输出（token） -0.585%。步时缩短但每步有效产出下降，复核同窗草稿计数与回滚
- 128K/1K（90% 命中） C=40，MTP 每步输出（token） -2.23%。步时缩短但每步有效产出下降，复核同窗草稿计数与回滚
- 128K/1K（90% 命中） C=48，MTP 每步输出（token） -1.41%。步时缩短但每步有效产出下降，复核同窗草稿计数与回滚

## 实验记录

|运行|阶段|版本|场景|变更|命中/机会|判定|证据|
|---|---|---|---|---|---|---|---|
|c8_4die_stock_8k|基线寻优|4ec488863837a0b4562a6217c302c3fa96652d9f|8K/1K|冻结 Tuned Stock 基线（8K/1K C=1）|未知|基线|../stock/tuned.json|
|c8_4die_stock_16k|基线寻优|4ec488863837a0b4562a6217c302c3fa96652d9f|16K/1K|冻结 Tuned Stock 基线（16K/1K C=1）|未知|基线|../stock/tuned.json|
|c8_4die_stock_128k_cap|基线寻优|4ec488863837a0b4562a6217c302c3fa96652d9f|128K/1K（90% 命中）|冻结 Tuned Stock 基线（128K90 达标点 C=32）|未知|基线|../stock/tuned.json|
|c8_4die_standalone_ablation|收益排序|standalone_c8_v2_local|128K/1K（90% 命中）|完成 12 项候选优化的 AB/BA 平衡消融与 A3 硬件微基准校准|未知|采纳|../standalone/ranking_summary.json|
|c8_4die_p1_local_argmax|框架验证|6db6be7488f908eccf4c95ccc196c91e9b1de34a|128K/1K（90% 命中）|P1：移植 MTP 贪心草稿本地 TP ArgMax（opt_local_argmax）|4/4|采纳|../vllm_port/P1_lmhead_nz_local_argmax/final.json|
|c8_4die_p2_gdn_norm_gated_dq_revert|框架验证|46d6e89c5|128K/1K（90% 命中）|尝试移植 opt_gdn_norm_gated_dq 并在严格贪心门禁下回退|0/48|回退|../../c8_2die/vllm_port/P2_all6_verified/suite.raw.json|
|c8_4die_p3_7opts|框架验证|adbe63c1ffb8645d2249da897d3680020fc48f16|128K/1K（90% 命中）|P3：首轮 7 项 bit-exact 优化组合验收（含 F.linear NZ lm_head、GDN 共享量化、QFA 三合一与原地输出等）|7/7|采纳|../vllm_port/P3_bitexact_7opts/final.json|
|c8_4die_p4_inplace_ar_gdn_hoist|框架验证|5cb47192970f7d95624dd0f3295eb4f883e43bb3|128K/1K（90% 命中）|P4：原地 TP AllReduce + GDN 每步索引提升（opt_inplace_row_all_reduce + opt_gdn_hoist_cache_indices）|134/134|采纳|../vllm_port/P4_inplace_ar_gdn_hoist/final.json|
|c8_4die_p5_prefill_sp_repeat1|框架验证|de56c39f7376abfa6aa1de206d3c9c526e960dbb|128K/1K（90% 命中）|P5 v2：全量 10 项 bit-exact 优化第 1 轮完整双拓扑验证|128/128|采纳|../vllm_port/P5_adaptive_prefill_sp_v2/final.json|
|c8_4die_final_8k|框架验证|b5d9af56f49be0278e726ae3328e0d4229ee0fdd|8K/1K|Release HEAD（b5d9af56f49b，10 项 bit-exact 优化）8K/1K C=1 终验|10/10|采纳|../vllm_port/final/final.json|
|c8_4die_final_16k|框架验证|b5d9af56f49be0278e726ae3328e0d4229ee0fdd|16K/1K|Release HEAD（b5d9af56f49b，10 项 bit-exact 优化）16K/1K C=1 终验|10/10|采纳|../vllm_port/final/final.json|
|c8_4die_final_opt_lmhead_nz|框架验证|b5d9af56f49be0278e726ae3328e0d4229ee0fdd|128K/1K（90% 命中）|最终 HEAD 终验：F.linear(x, FRACTAL_NZ) lm_head 零误差加速（target + 4 MTP draft）|5/5|采纳|../vllm_port/final/final.json|
|c8_4die_final_opt_local_argmax|框架验证|b5d9af56f49be0278e726ae3328e0d4229ee0fdd|128K/1K（90% 命中）|最终 HEAD 终验：MTP 贪心草稿本地 TP ArgMax 消除 4 次全词表 AllGather|4/4|采纳|../vllm_port/final/final.json|
|c8_4die_final_opt_gemma_norm_preadd|框架验证|b5d9af56f49be0278e726ae3328e0d4229ee0fdd|128K/1K（90% 命中）|最终 HEAD 终验：AscendGemmaRMSNorm 预缓存 1+w 消除 167 次 Add/步|167/167|采纳|../vllm_port/final/final.json|
|c8_4die_final_opt_cos_sin_hoist|框架验证|b5d9af56f49be0278e726ae3328e0d4229ee0fdd|128K/1K（90% 命中）|最终 HEAD 终验：split_qkv_rmsnorm_mrope 直接传入 positions 与 weight_offset=1.0 消除 40 次 Index/IndexCheck/步|20/20|采纳|../vllm_port/final/final.json|
|c8_4die_final_opt_gdn_shared_norm_quant|框架验证|b5d9af56f49be0278e726ae3328e0d4229ee0fdd|128K/1K（90% 命中）|最终 HEAD 终验：48 层 GDN 共享位等价 ascend_shared_dynamic_quant_int8 消除 48 次 DynamicQuant/步|48/48|采纳|../vllm_port/final/final.json|
|c8_4die_final_opt_gdn_hoist_cache_indices|框架验证|b5d9af56f49be0278e726ae3328e0d4229ee0fdd|128K/1K（90% 命中）|最终 HEAD 终验：每步提升 GDN conv/state 索引切片与 int32 转换消除 77 次 Slice/步|77/77|采纳|../vllm_port/final/final.json|
|c8_4die_final_opt_qfa_kv_scatter_fused|框架验证|b5d9af56f49be0278e726ae3328e0d4229ee0fdd|128K/1K（90% 命中）|最终 HEAD 终验：QFA 三合一 PA_NZ 写回算子 scatter_kv_and_descale 消除 40 次 Triton 启动/步|20/20|采纳|../vllm_port/final/final.json|
|c8_4die_final_opt_qfa_direct_out|框架验证|b5d9af56f49be0278e726ae3328e0d4229ee0fdd|128K/1K（90% 命中）|最终 HEAD 终验：QFA quant_flash_attn 直接传入 out=(out_slice, empty_lse) 原地写回消除 QFA 后 TensorMove|13/13|采纳|../vllm_port/final/final.json|
|c8_4die_final_opt_inplace_row_all_reduce|框架验证|b5d9af56f49be0278e726ae3328e0d4229ee0fdd|128K/1K（90% 命中）|最终 HEAD 终验：RowParallelLinear/Embedding 原地 TP AllReduce 消除 134 次 TensorMove/步与 298 次 Prefill TensorMove|140/140|采纳|../vllm_port/final/final.json|
|c8_4die_final_opt_prefill_adaptive_sp_mmrs|框架验证|b5d9af56f49be0278e726ae3328e0d4229ee0fdd|128K/1K（90% 命中）|最终 HEAD 终验：T>=4096 大预填充位等价自适应 SP（INT8 AllGather + TP=2 FRACTAL_NZ MMRS / TP>2 QBM+RS）|128/128|采纳|../vllm_port/final/final.json|

缺少三负载联合验收记录，不能确认独立引擎硬件极限。

## A2 与 A3 兼容性

兼容性核对构建、加载、路径选择、回退和精度。性能变化仅对照各自的调优基线，8K 和 16K 为整波吞吐，128K 为达标容量。

|硬件|兼容性|各负载吞吐变化|证据|
|---|---|---|---|
|A2|待实机验证|未核验|—|
|A3|通过（Ascend910_9382，A3-syn-21:Atlas800I-A3-Ascend910-9382-ascend910_9391:dies=12,13,14,15(4dies,NPU6-SIO+NPU7-SIO,HCCS_SW)）|8K +6.20%　16K +7.06%　128K +13.24%|A3/device.json|

- A3 · opt_lmhead_nz　优化路径（优化 5 次，回退 0 次）
- A3 · opt_local_argmax　优化路径（优化 4 次，回退 0 次）
- A3 · opt_gemma_norm_preadd　优化路径（优化 167 次，回退 0 次）
- A3 · opt_cos_sin_hoist　优化路径（优化 20 次，回退 0 次）
- A3 · opt_gdn_shared_norm_quant　优化路径（优化 48 次，回退 0 次）
- A3 · opt_gdn_hoist_cache_indices　优化路径（优化 77 次，回退 0 次）
- A3 · opt_qfa_kv_scatter_fused　优化路径（优化 20 次，回退 0 次）
- A3 · opt_qfa_direct_out　优化路径（优化 13 次，回退 0 次）
- A3 · opt_inplace_row_all_reduce　优化路径（优化 140 次，回退 0 次）
- A3 · opt_prefill_adaptive_sp_mmrs　优化路径（优化 128 次，回退 0 次）

双平台兼容性验收尚未完成。

## 最终版本 b5d9af56f49be0278e726ae3328e0d4229ee0fdd

- L1 算子精度　通过　../../patches/dispatch_and_l1_tests.log
- L2 模型精度　通过　../vllm_port/final/final.json
- L3 系统正确性　通过　../vllm_port/final/comparison.json
- L4 业务评估　通过　../../gpqa_diamond/verify_accuracy.json
