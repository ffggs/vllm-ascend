# Qwen3.8-27B W8A8C8 昇腾 A3 性能优化与实测结果

本文记录 2026-12-24 的实验。在混部参数相同的条件下，4-die 在 128K90、并发 32 下的满批吞吐从 **1699.3 提升到 1862.7 tok/s**。2-die 在稳态 TPOT ≤ 20 ms 的已测并发点中，最高达标并发从 **12 提升到 16**。

| 项目 | 本次测试使用的版本与参数 |
|---|---|
| 模型与硬件 | `Eco-Tech/Qwen3.8-27B-W8A8C8`，Atlas 800I A3（`Ascend910_9382`） |
| 推理配置 | `--quantization ascend --kv-cache-dtype int8`。混部使用 `mtp=4`，2P2D 最终配置使用 `mtp=3`。 |
| vLLM | [`4cc0dd4cb95e`](https://github.com/vllm-project/vllm/commit/4cc0dd4cb95e7cbe783e2532778520cfda95b914) |
| vLLM Ascend 基线 | [`4ec488863`](https://github.com/ffggs/vllm-ascend/commit/4ec488863837a0b4562a6217c302c3fa96652d9f)（`v0.35.0rc1`） |
| 性能测试版本 | `opt/qwen38-27b-w8a8c8` 分支的 [`63c8738fc`](https://github.com/ffggs/vllm-ascend/commit/63c8738fc9a3ac2bc9bb4825a51d11d205021b68)。后续文档提交不计入代码差异。 |
| 优化提交 | 5 个提交的作者和提交者均为 `zhangshuai404`。文末列出了从 Git 历史导出补丁的方法。 |

源码、[实验资料索引](README.md)和[五个提交的补丁](patches_v2/)均可从本仓库访问。Wave 1 的报告与补丁保留为阶段记录。第六节说明如何从 Git 历史导出相同的代码改动。

---

## 一、测试结果概览

| 工作模块 | 状态 | 核心结论与产物路径 |
|---|---|---|
| **Wave 1 框架与通信优化（Commit 1～4，`b5d9af56f`）** | ✅ 已完成并双拓扑终验 | 4-die 和 2-die 贪心输出逐 token 一致，Decode Kernel 启动 `-501 次/步 (-23.1%)`，[`docs/review.md`](docs/review.md) |
| **Wave 2 定制 AscendC 算子与参数调优（Commit 5，`63c8738fc`）** | ✅ 已完成双拓扑验证 | 3 个融合算子的 34 组测试均通过逐元素校验。混部以 `mbt=32768` 重新测量基线和优化版。见 [`custom_ops_v2/l1_0ulp_results.txt`](custom_ops_v2/l1_0ulp_results.txt)。 |
| **混部 Colocated `2K/200` 高并发对比（2-die C=32 / 4-die C=64）** | ✅ 已完成 | 4-die 吞吐 `+9.9%` / TPOT P99 `-19.6%`；2-die 吞吐 `+9.4%` / TTFT P99 `-5.8%` |
| **4-die GPQA Diamond L4 业务精度回归（`63c8738fc`）** | ✅ 已完成 | 198×4=792 对，`90.28%` vs Stock `90.03%`（`+0.25 pp`，`errors=0`），端到端吞吐 `1897.2 → 2100.0 tok/s`（**`+10.7%`**），[`gpqa_diamond/verify_accuracy_v2.json`](gpqa_diamond/verify_accuracy_v2.json) |
| **PD 分离 `2K/200`：2P2D 寻优（8 组）+ 优化版 3-repeat** | ✅ 已完成 | `MooncakeConnectorV2` (`use_ascend_direct=True`, `use_layerwise=True`)，外部 KV 命中 `100.0%`，C=32/64/96 均实现 TPOT P99 `15.16–15.56 ms`，[`pd_2k200/2p2d/final_opt/summary.json`](pd_2k200/2p2d/final_opt/summary.json) |
| **PD 分离后续测试** | 未完成 | 本次记录缺少 4P4D 正式结果和两种拓扑的 Stock 基线，无法计算 PD 模式的优化增益。 |

---

## 二、5 个优化提交的改动与收益

从 `4ec488863` 到 `63c8738fc`，`git diff --shortstat` 显示共改动 **41 个文件（新增 27 个，修改 14 个），`+2688 / -66` 行**。前 4 个提交修改 11 个 Python 文件（`+867 / -59`）。第 5 个提交包含 30 个 `csrc/` 文件，并再次修改了 3 个 Python 文件。下表逐行统计每个提交相对其父提交的差异，跨提交修改同一文件时会重复计数。

### 2.1 提交总览

| # | 提交 | 优化方向 | 改动规模 | 实现 | 实测变化（4-die / 2-die） | 精度验证 |
|---:|---|---|---:|---|---|---|
| **1** | [`70e40adb0`](https://github.com/ffggs/vllm-ascend/commit/70e40adb0016c2465666cdb55780a34f4693b541) | **词表头与 MTP 贪心草稿通信优化** | 2 文件 `+143/-1` | `lm_head` 权重 `FRACTAL_NZ` 加速 + MTP 贪心草稿本地 TP `ArgMax` | Decode `lm_head` `-0.36/-0.33 ms`，`hcom_allGather` `-0.59/-0.44 ms`（合计 **`0.94 / 0.77 ms/步`**） | Wave 1 贪心对齐 |
| **2** | [`6932396ca`](https://github.com/ffggs/vllm-ascend/commit/6932396ca93780e413eb19ac3d25f914c7a4d9d8) | **Norm / RoPE / GDN 冗余计算与图外开销消除** | 4 文件 `+192/-46` | 预缓存 `GemmaRMSNorm (1+w)`、mRoPE `positions` 直接传入、48 层 GDN 共享 `DynamicQuant`、GDN 每步索引提升 | Decode **`-332` 次 Kernel/步**、**`-2.11 / -1.91 ms/步`**；16K Prefill `-96` 次 `DynamicQuant`、**`-28 ms`** | Wave 1 贪心对齐 |
| **3** | [`d5fbf544c`](https://github.com/ffggs/vllm-ascend/commit/d5fbf544cb559ebd95e75f81e5a04f08de49d3ea) | **QFA INT8 访存与写回融合** | 2 文件 `+137/-9` | 三合一 Triton 算子 `scatter_kv_and_descale` 合并 KV/descale PA_NZ 写回 + `quant_flash_attn` 原地输出 `out=` | Decode `-40` 次 Triton 启动（`-0.32/-0.26 ms`）+ 消除 13 次 QFA 后 `TensorMove` | Wave 1 贪心对齐 |
| **4** | [`b5d9af56f`](https://github.com/ffggs/vllm-ascend/commit/b5d9af56f49be0278e726ae3328e0d4229ee0fdd) | **TP 原地通信与 Prefill 自适应序列并行（SP）** | 5 文件 `+395/-3` | `RowParallelLinear` / `Embedding` 原地 AllReduce + 大预填充自适应 SP（本提交要求 `T ≥ 4096`，Commit 5 增加上限） | Decode `TensorMove` `157→4`（**`-1.14/-1.22 ms/步`**）；16K Prefill `TensorMove -28.9 ms`、通信净省 `34.5 ms`、`AddRmsNormDynamicQuant` 省 `28.26 ms`，**16K TTFT `-11.8% / -12.0%`** | Wave 1 贪心对齐 |
| **5** | [`63c8738fc`](https://github.com/ffggs/vllm-ascend/commit/63c8738fc9a3ac2bc9bb4825a51d11d205021b68) | **AscendC 融合量化与 GDN 去转置** | 33 文件 `+1833/-19` | 融合 SwiGLU、GatedRMSNorm、AddRMSNorm 各自的动态量化，GDN 改用 3D `index_copy_(0)`，限制自适应 SP 的长度 | 同参数对比 Stock，4-die 16K TTFT 降低 13.7%，2-die 128K90 并发 16 吞吐提高 12.3% | L1 34/34 通过，GPQA 90.28% |

> 表中第 5 行给出最终版本相对 Stock 的累计收益。各阶段的批量参数和对照版本见第 2.3 节。

### 2.2 逐提交说明

下文的 Wave 1 Profiler 数字来自 Stock 与 `b5d9af56f` 的对比。Decode 使用 128K90，4-die 并发 32，2-die 并发 16。Prefill 默认列出 4-die 16K 的结果。各算子的耗时可能重叠，端到端收益以实际测量为准。两种拓扑的归档分别为 [`c8_4die/vllm_port/final/profiles/out/exact_step_activation.json`](c8_4die/vllm_port/final/profiles/out/exact_step_activation.json) 和 [`c8_2die/vllm_port/final/profiles/out/exact_step_activation.json`](c8_2die/vllm_port/final/profiles/out/exact_step_activation.json)。

#### Commit 1：`70e40adb0` — `lm_head` FRACTAL_NZ 加速与 MTP 贪心草稿本地 TP ArgMax

- **提交信息**：`perf(ascend): accelerate lm_head with bit-exact FRACTAL_NZ and local TP argmax for greedy MTP draft`
- 修改了 [`vllm_ascend/ops/vocab_parallel_embedding.py`](../vllm_ascend/ops/vocab_parallel_embedding.py)、[`vllm_ascend/worker/v2/spec_decode/target_dependent_ar/speculator.py`](../vllm_ascend/worker/v2/spec_decode/target_dependent_ar/speculator.py)。
- **实现方式**
  1. **按需缓存词表权重。** `_maybe_apply_nz_lm_head` 在首次满足条件且未捕获图时，将未量化的 BF16/FP16 权重按原 `[N,K]` 形状转换为 `FRACTAL_NZ`，通过 `F.linear` 投影。缓存键包含权重版本、地址和形状。关闭 NZ 或不满足设备、布局等条件时沿用原路径。
  2. **缩小贪心草稿的通信量。** 词表大小为 248320。符合条件时，`sample_draft` 调用 `get_draft_top_tokens`，各 TP 分片先选局部候选，再汇总候选值和索引。需要完整草稿 logits、启用接受率估计等情况下回退到父类实现。
- **实测证据（128K90 Decode Profiler）**：
  - `lm_head` 100% 命中 `FRACTAL_NZ`（5/5 次/步，ND 降为 0）：4-die `3.053 → 2.694 ms`（**`-0.359 ms/步`**），2-die `5.140 → 4.806 ms`（**`-0.334 ms/步`**）。
  - `hcom_allGather_`：4-die `1.103 → 0.518 ms`（**`-0.585 ms/步`**），2-die `0.771 → 0.335 ms`（**`-0.436 ms/步`**）。
  - **P1 与 Stock 的阶段对比（4-die `128K90 C=32`）**：单步 `67.67 → 67.01 ms`，满批吞吐 `1601.5 → 1674.7 tok/s`（**`+4.6%`**），稳态 TPOT `19.98 → 19.11 ms`。

#### Commit 2：`6932396ca` — GemmaRMSNorm / mRoPE 预缓存、GDN 共享量化与每步索引提升

- **提交信息**：`perf(ascend): pre-cache GemmaRMSNorm/mRoPE, share GDN dynamic quant, and hoist GDN per-step indices`
- 修改了 [`vllm_ascend/attention/gdn.py`](../vllm_ascend/attention/gdn.py)、[`vllm_ascend/models/common/ops/fused_norm_quant.py`](../vllm_ascend/models/common/ops/fused_norm_quant.py)、[`vllm_ascend/ops/layernorm.py`](../vllm_ascend/ops/layernorm.py)、[`vllm_ascend/patch/worker/patch_qwen3_5.py`](../vllm_ascend/patch/worker/patch_qwen3_5.py)。
- **实现方式**
  1. **缓存归一化权重。** 权重加载后，`AscendGemmaRMSNorm` 在 NPU 上缓存 `1 + w`。缓存缺失时仍现场计算。实测每步少 167 次 `Add`。
  2. **mRoPE 缓存。** 预备 BF16 的旋转位置缓存。布局和数据类型符合要求时，`triton_split_qkv_rmsnorm_mrope` 直接接收缓存、`positions` 和 `weight_offset=1.0`，否则仍使用显式索引。实测每步少 40 次 `Index` / `IndexCheck`。
  3. **GDN 共享量化。** 当 `in_proj_qkvz` 与 `in_proj_ba` 都使用逐 token 对称 INT8 量化且满足输入条件时，`ascend_shared_dynamic_quant_int8` 产生可复用的 `QuantizedActivation`。实测 Decode 每步少 48 次 `DynamicQuant`，16K Prefill 少 96 次。
  4. **复用 GDN 索引。** 首次使用时把卷积索引、按需展平的状态索引以及转为 `int32` 的接受数缓存在本步的 `attn_metadata` 上，后续层复用。实测每步少 77 次 `Slice`。
- **实测证据（Profiler）**：
  - Decode 单步累计减少 **332 次 Kernel 启动**：`Add` `-0.318/-0.326 ms`、`Index+IndexCheck` `-1.042/-0.936 ms`、`DynamicQuant` `-0.450/-0.346 ms`、`Slice` `-0.300/-0.300 ms`，合计节省 **`~2.11 ms/步`（4-die）/ `~1.91 ms/步`（2-die）**。
  - 16K Prefill：`DynamicQuant` 耗时 `46.565 → 25.240 ms`（减少约 21.33 ms），`Index+IndexCheck` `6.51 → 0.14 ms`（**`-6.37 ms`**）。

#### Commit 3：`d5fbf544c` — QFA INT8 PA_NZ 三合一写回融合与原地输出

- **提交信息**：`perf(ascend): fuse QFA INT8 PA_NZ KV/descale scatter and write quant_flash_attn output in place`
- 修改了 [`vllm_ascend/attention/attention_int8_gqa.py`](../vllm_ascend/attention/attention_int8_gqa.py)、[`vllm_ascend/ops/triton/qfa_kv_scatter.py`](../vllm_ascend/ops/triton/qfa_kv_scatter.py)。
- **实现方式**
  1. **合并三次写回。** 在已有的 `qfa_kv_scatter.py` 中增加 `scatter_kv_and_descale`。当头数和分片数满足 2 的幂要求，且 K/V 缓存布局兼容时，`_scatter_kv_and_descale_kernel` 一次写回 K、V 和 K descale。布局不兼容时仍分三次写入。实测每步 60 次启动降至 20 次。
  2. **直接写入输出。** 输出切片连续时向 `quant_flash_attn` 传入 `out=(out_slice, empty_lse)`。若切片不连续或返回张量的地址不同，代码仍执行 `copy_`。
- **实测证据（Profiler + P3 端到端）**：
  - Scatter 耗时：4-die `0.506 → 0.182 ms`（**`-0.324 ms/步`**），2-die `0.465 → 0.202 ms`（**`-0.263 ms/步`**）；QFA 后 `TensorMove` `13.0 → 0.0`。
  - **阶段实验 P3 与 Stock 的端到端对比**
    - 4-die：`8K C=1` 步时 `21.51 → 20.50 ms`（`-4.7%`）；`128K90 C=32` 步时 `67.67 → 64.44 ms`（`-4.8%`），满批吞吐 `1601.5 → 1715.2 tok/s`（**`+7.1%`**）。
    - 2-die：`8K C=1` 步时 `28.20 → 27.07 ms`（`-4.0%`）；`128K90 C=16` 步时 `68.18 → 65.59 ms`（`-3.8%`），稳态 TPOT `20.93 → 19.67 ms`（**首次进入 `≤20 ms` SLA 达标区间**）。

#### Commit 4：`b5d9af56f` — RowParallel / Embedding 原地 AllReduce 与大预填充位等价自适应 SP

- **提交信息**：`perf(ascend): eliminate row-linear/embedding AllReduce copies and add bit-exact adaptive prefill SP with INT8 AllGather/MMRS`
- 修改了 [`vllm_ascend/ops/linear.py`](../vllm_ascend/ops/linear.py)、[`vllm_ascend/ops/linear_op.py`](../vllm_ascend/ops/linear_op.py)、[`vllm_ascend/ops/register_custom_ops.py`](../vllm_ascend/ops/register_custom_ops.py)、[`vllm_ascend/ops/vocab_parallel_embedding.py`](../vllm_ascend/ops/vocab_parallel_embedding.py)、[`vllm_ascend/patch/worker/patch_qwen3_5.py`](../vllm_ascend/patch/worker/patch_qwen3_5.py)。
- **实现方式**
  1. **原地 AllReduce。** 行并行线性层和标准 TP 词嵌入路径调用 `ascend_tp_all_reduce_inplace`。通信器缺失或启用量化 AllReduce 时，仍可走通用归约并按需复制结果。
  2. **自适应序列并行。** 本提交在 `T ≥ 4096` 时尝试启用 Prefill SP。各卡分片执行 Norm 和量化，分别 AllGather INT8 激活和 FP32 缩放因子。此时 TP=2 选择融合 MMRS，其余支持的 TP 规模使用量化矩阵乘和 ReduceScatter。Commit 5 调整了长度限制和归约路径，详见下节。
- **实测证据（Profiler + Wave 1 终验 `b5d9af56f`）**：
  - Decode `TensorMove`（含 Commit 3）：`157 → 4`（**`-97.5%`**，4-die **`-1.140 ms/步`**，2-die **`-1.223 ms/步`**）；Decode 每步总 Kernel 启动量较 Stock 精确减少 **`501 次/步`（`2167 → 1666`，`-23.1%`）**。
  - 4-die 16K Prefill 的 `TensorMove` 从 304 次降到 6 次，耗时从 29.463 降到 0.565 ms。AllReduce 减少 171.696 ms，ReduceScatter 增加 94.573 ms，AllGather 增加 42.666 ms，三项累计减少约 34.46 ms。`AddRmsNormDynamicQuant` 从 48.648 降到 20.392 ms。
  - **Wave 1 最终版本与同配置 Stock 的端到端对比**
    - 4-die：`16K TTFT` `1137.55 → 1003.13 ms`（**`-11.8%`**），`8K TTFT` `615.7 → 555.0 ms`（**`-9.9%`**）；`128K90 C=32` 满批吞吐 `1601.5 → 1813.6 tok/s`（**`+13.2%`**），稳态 TPOT `19.98 → 17.64 ms`。
    - 2-die：`16K TTFT` `1663.1 → 1463.3 ms`（**`-12.0%`**），`8K TTFT` `825.0 → 749.1 ms`（**`-9.2%`**）；`128K90` 达标并发从 `C=12 (711.3 tok/s)` 跃升至 **`C=16 (837.3 tok/s @ 19.11 ms)`（`+17.7%` 达标点吞吐提升）**。

#### Commit 5：`63c8738fc` — AscendC 融合量化、GDN 去转置与大批量控制

- **提交信息**：`perf(ascend): add 0-ULP AscendC fused dynamic-quant ops (SwiGLU, GatedRMSNorm, AddRMSNorm) and eliminate GDN merge transposes`
- 新增 27 个文件，分布在 [`csrc/attention/add_rms_norm_bf16_dynamic_quant/`](../csrc/attention/add_rms_norm_bf16_dynamic_quant/)、[`csrc/attention/gated_rmsnorm_bf16_dynamic_quant/`](../csrc/attention/gated_rmsnorm_bf16_dynamic_quant/)、[`csrc/attention/swiglu_bf16_dynamic_quant/`](../csrc/attention/swiglu_bf16_dynamic_quant/)。每个目录各有 9 个文件，包含 CMake 配置、算子定义、形状推导、切分逻辑、设备核和 PyTorch 适配层。
- 构建及注册修改了 [`csrc/build_aclnn.sh`](../csrc/build_aclnn.sh)、[`csrc/torch_binding.cpp`](../csrc/torch_binding.cpp)、[`csrc/torch_binding_meta.cpp`](../csrc/torch_binding_meta.cpp)。
- Python 接入修改了 [`vllm_ascend/attention/gdn.py`](../vllm_ascend/attention/gdn.py)、[`vllm_ascend/ops/linear.py`](../vllm_ascend/ops/linear.py)、[`vllm_ascend/patch/worker/patch_qwen3_5.py`](../vllm_ascend/patch/worker/patch_qwen3_5.py)。

**算子接入与适用条件**

构建脚本将 3 个算子加入 `ascend910_93` 的编译列表。`torch_binding.cpp` 注册执行实现，`torch_binding_meta.cpp` 注册 Meta 实现。代码会检查硬件能力、算子可用性、输入类型和量化方式。以下条件决定实际调用路径。

1. **SwiGLU + 动态量化。** `_can_use_swiglu_dynamic_quant` 要求二维 BF16 输入，`gate_up` 宽度是 128 的倍数且不超过 32768，`down_proj` 接受并行的逐 token INT8 输入。本模型 TP=4 和 TP=2 的输入宽度分别为 8704 和 17408，SwiGLU 输出宽度减半。常规路径通过 `direct_register_custom_op` 注册执行函数和 `fake_impl`。
2. **GatedRMSNorm + 动态量化。** GDN 的打包路径要求每头维度为 128、本地 V 头数不超过 64，并检查门控方式和输出投影等条件。实际 token 数 `M ≤ 2048` 时调用融合核，门控按 `z / (1 + exp(-z))` 计算。`M > 2048` 时先执行 `norm.forward_oot`，再按每块最多 4096 行调用 `npu_dynamic_quant`。
3. **AddRMSNorm + 动态量化。** GDN 输入有残差、两路投影均支持共享量化时，检查二维 BF16 输入和残差的宽度是否相同、为 64 的倍数且不超过 8192。算子在 `M ≤ 48` 时回读已舍入的 BF16 残差，`M > 48` 时保留 FP32 累加结果。两条路径均输出 BF16 残差供后续层使用。

**GDN 和自适应 SP**

- 混合步把四维张量的 `index_copy_(1)` 改为三维张量的 `index_copy_(0)`。按提交记录，每步减少 192 次转置。`row_linear_w8a8_sp_rs` 可直接使用 `QuantizedActivation` 的数据和缩放因子。
- 最终代码在 `_run_qwen3_5_model_maybe_adaptive_sp` 中使用 `T = positions.shape[-1]`。仅当 `4096 ≤ T ≤ 16384` 时尝试自适应 SP，另需满足 `qwen3_5_text` 稠密模型、TP 为 2/4/8、PP 和 PCP 均为 1、有 Prefill、未编译且未捕获图等条件。实测覆盖 TP=2 和 TP=4。
- 最终入口对上述 TP 规模均设置 `use_fused_mmrs=False`，行并行投影使用 `npu_quant_matmul` 加 `reduce_scatter_tensor`。中间结果 `qa_full`、`gate_up` 和 `act` 在使用后释放。`T > 16384` 时回到常规前向，各融合算子仍分别检查自己的启用条件。实验参数 `max_num_batched_tokens=32768` 表示调度预算。
- 在这组 2-die 测试中，原记录的 `NPUCachingAllocator OOM` 告警从 12 次降至 0 次。该结果仅适用于本次工作负载和运行配置。

**L1 算子对照测试**

归档的 [`custom_ops_v2/test_l1_0ulp.py`](custom_ops_v2/test_l1_0ulp.py) 和 [`custom_ops_v2/l1_0ulp_results.txt`](custom_ops_v2/l1_0ulp_results.txt) 共记录 34 组测试，包含相同形状使用不同权重类型的情况。所有组的 INT8 输出和缩放因子均与参考实现相等。表内耗时来自独立算子测试，SwiGLU 按 64 个主干层和 1 个 MTP 层估算，另外两项按 48 个 GDN 层估算。估算值与端到端测量分开列示。

| 算子与输入 | 组数 | 参考耗时 (μs) | 融合耗时 (μs) | 加速比 | 估算节省 (ms) |
|---|---:|---:|---:|---:|---:|
| SwiGLU（65 层），`M ≤ 320, H=8704/17408` | 7 | 47.1–49.3 | 23.3–24.4 | 1.93–2.11× | 1.48–1.68 |
| SwiGLU（65 层），`M=16384, H=8704` | 1 | 550.8 | 392.2 | 1.40× | 10.31 |
| SwiGLU（65 层），`M=16384, H=17408` | 1 | 1123.7 | 678.0 | 1.66× | 28.98 |
| GatedRMSNorm（48 层），`M ≤ 1435, 头数=12/24` | 14 | 135.9–139.0 | 35.3–37.3 | 3.67–3.89× | 4.77–4.95 |
| GatedRMSNorm（48 层），`M=16384, 头数=12` | 2 | 239.0–239.1 | 291.4–292.1 | 0.82× | −2.55 至 −2.51 |
| GatedRMSNorm（48 层），`M=16384, 头数=24` | 2 | 504.1–515.6 | 444.3–444.8 | 1.13–1.16× | 2.87–3.40 |
| AddRMSNorm（48 层），`M ≤ 320, D=5120` | 5 | 61.4–63.8 | 40.1–40.7 | 1.51–1.58× | 0.99–1.13 |
| AddRMSNorm（48 层），`M=1435, D=5120` | 1 | 72.6 | 56.4 | 1.29× | 0.78 |
| AddRMSNorm（48 层），`M=16384, D=5120` | 1 | 884.7 | 599.4 | 1.48× | 13.69 |

按每组的量化输出形状 `M × H/2`、`M × 头数 × 128` 和 `M × D` 计算，三项合计比较了 **470,972,160** 个 INT8 元素。AddRMSNorm 另核对了 **94,115,840** 个 BF16 残差元素。GatedRMSNorm 使用 FP32 和 BF16 两类权重。其 16K 数据来自单独调用融合核的测试，模型前向在这个长度使用分块量化，表中负值表示融合核耗时增加。

- **Wave 2 与 Wave 1 的阶段对比**。以下差值同时包含代码更新和 `max_num_batched_tokens` 从 16384 到 32768 的变化。同参数 Stock 对比见第 3.1 节。
  - 4-die：`8K C=1` 步时 `20.31 → 19.80 ms`（`-0.51 ms`，**突破 `<20 ms/步`**）；`16K TTFT` `1003.1 → 982.5 ms`（**`-20.6 ms`**）；`128K90 C=32` 步时 `63.50 → 61.61 ms`（**再降 `-1.89 ms`**）；`128K90 C=48` 步时 `91.61 → 88.54 ms`（**再降 `-3.07 ms`**）。
  - 2-die：`8K C=1` 步时 `26.85 → 26.52 ms`（`-0.33 ms`）；`128K90 C=16` 步时 `64.53 → 62.49 ms`（**再降 `-2.04 ms`**，满批吞吐 `837.3 → 857.3 tok/s`）；`128K90 C=24` 步时 `85.38 → 82.91 ms`（**再降 `-2.47 ms`**，满批吞吐 `972.8 → 1019.3 tok/s`，稳态 TPOT 仍高于 20 ms）。

---

### 2.3 阶段实验与最终版本

`mbt` 表示 `max_num_batched_tokens`。P1、P3、P4 是整理为 5 个提交之前的实验检查点，各自的改动集合与最终提交的划分有差异。[实验资料索引](README.md)列出了两种拓扑的基线、各阶段数据与最终报告。

| 阶段 / 版本 | 4-die `8K C=1` step (ms) | 4-die `16K` TTFT (ms) | 4-die `128K90 C=32` step / 吞吐 | 2-die `16K` TTFT (ms) | 2-die `128K90 C=16` step / 吞吐 |
|---|---:|---:|---:|---:|---:|
| Tuned Stock (`4ec488863`, `mbt=16384`) | 21.51 | 1137.5 | 67.67 ms / 1601.5 tok/s | 1663.1 | 68.18 ms / 764.3 tok/s (超限) |
| P1（`6db6be7488`，词表头与本地 ArgMax） | 21.52 | 1144.3 | 67.01 ms / 1674.7 tok/s | 1662.3 | 68.31 ms / 782.3 tok/s (超限) |
| P3（`adbe63c1ff`，Norm/GDN/QFA） | 20.50 | 1117.9 | 64.44 ms / 1715.2 tok/s | 1641.2 | 65.59 ms / 813.6 tok/s (**达标**) |
| P4（`5cb4719297`，原地归约与 GDN 索引复用） | 20.65 | 1073.9 | 63.19 ms / 1765.2 tok/s | 1611.4 | 64.28 ms / 843.9 tok/s (**达标**) |
| **Wave 1 Final（`b5d9af56f`，Commit 1～4，`mbt=16384`）** | **20.31** | **1003.1** | **63.50 ms / 1813.6 tok/s** | **1463.3** | **64.53 ms / 837.3 tok/s** |
| *对比基准：独立引擎全开（12 项实验，含 1-ULP 漂移）* | — | — | — | *1816.2* | *65.93 ms / 720.0 tok/s* |
| Tuned Stock v2（`4ec488863`，`mbt=32768`） | 21.78 | 1138.0 | 67.41 ms / 1699.3 tok/s | 1659.5 | 68.65 ms / 763.4 tok/s (超限) |
| **Wave 2 Final（`63c8738fc`，Commit 1～5，`mbt=32768`）** | **19.80** | **982.5** | **61.61 ms / 1862.7 tok/s** | **1497.7** | **62.49 ms / 857.3 tok/s** |

---

## 三、优化版本 `63c8738fc` 的实测结果

### 3.1 混部测试

Stock 和优化版都使用 `max_num_batched_tokens=32768`、`mtp=4` 和 INT8 KV Cache。128K90 指 128K 输入、约 90% 前缀缓存命中率，达标条件为稳态 TPOT ≤ 20 ms。下表的达标上限只在实测并发点中选取。百分比依据未舍入的数据计算，`2K/200` 取三次测试的中位数。

#### 4-die（TP=4，Phy-ID `12,13,14,15`）

长短上下文数据见 [`c8_4die_v2/stock/tuned.json`](c8_4die_v2/stock/tuned.json) 和 [`c8_4die_v2/vllm_port/final/optimized.json`](c8_4die_v2/vllm_port/final/optimized.json)。2K/200 数据见 [`c8_4die_v2/stock/bench_2k200_c64.json`](c8_4die_v2/stock/bench_2k200_c64.json) 和 [`c8_4die_v2/vllm_port/final/bench_2k200_c64.json`](c8_4die_v2/vllm_port/final/bench_2k200_c64.json)。

| 负载场景 | 关键指标 | Stock (`4ec488863`) | Final (`63c8738fc`) | 实测提升 |
|---|---|---:|---:|---:|
| **8K/1K C=1** | TTFT P50 / 步时 / 稳态吞吐 | `612.2 ms` / `21.78 ms` / `175.0 tok/s` | **`548.8 ms`** / **`19.80 ms`** / **`192.5 tok/s`** | **TTFT -10.4% / 步时 -9.1% / 吞吐 +10.0%** |
| **16K/1K C=1** | TTFT P50 / 步时 / 稳态吞吐 | `1138.0 ms` / `21.88 ms` / `169.5 tok/s` | **`982.5 ms`** / **`19.90 ms`** / **`185.2 tok/s`** | **TTFT -13.7% / 步时 -9.0% / 吞吐 +9.3%** |
| **128K90 C=16** | 步时 / 稳态 TPOT / 满批吞吐 | `46.98 ms` / `13.35 ms` / `1198.9 tok/s` | **`41.81 ms`** / **`11.89 ms`** / **`1345.8 tok/s`** | **步时 -11.0% / TPOT -10.9% / 吞吐 +12.3%** |
| **128K90 C=32（SLA 达标点）** | TTFT P50 / 步时 / 稳态 TPOT / 满批吞吐 | `29319 ms` / `67.41 ms` / `18.83 ms` / `1699.3 tok/s` | **`27992 ms`** / **`61.61 ms`** / **`17.18 ms`** / **`1862.7 tok/s`** | **TTFT -4.5% / 步时 -8.6% / TPOT -8.8% / 吞吐 +9.6%** |
| **128K90 C=48** | 步时 / 稳态 TPOT / 满批吞吐 | `96.90 ms` / `27.70 ms` / `1732.6 tok/s` | **`88.54 ms`** / **`25.41 ms`** / **`1889.0 tok/s`** | **步时 -8.6% / 吞吐 +9.0%** |
| **`2K/200 C=64`** | TTFT P99 / TPOT P99 / 输出吞吐 | `8196.6 ms` / `58.12 ms` / `952.8 tok/s` | **`7704.8 ms`** / **`46.74 ms`** / **`1047.5 tok/s`** | **TTFT P99 -6.0% / TPOT P99 -19.6% / 吞吐 +9.9%** |

#### 2-die（TP=2，Phy-ID `12,13`）

长短上下文数据见 [`c8_2die_v2/stock/tuned.json`](c8_2die_v2/stock/tuned.json) 和 [`c8_2die_v2/vllm_port/final/optimized.json`](c8_2die_v2/vllm_port/final/optimized.json)。2K/200 数据见 [`c8_2die_v2/stock/bench_2k200_c32.json`](c8_2die_v2/stock/bench_2k200_c32.json) 和 [`c8_2die_v2/vllm_port/final/bench_2k200_c32.json`](c8_2die_v2/vllm_port/final/bench_2k200_c32.json)。

| 负载场景 | 关键指标 | Stock (`4ec488863`) | Final (`63c8738fc`) | 实测提升 |
|---|---|---:|---:|---:|
| **8K/1K C=1** | TTFT P50 / 步时 / 稳态吞吐 | `812.6 ms` / `28.32 ms` / `131.8 tok/s` | **`751.7 ms`** / **`26.52 ms`** / **`140.5 tok/s`** | **TTFT -7.5% / 步时 -6.3% / 吞吐 +6.6%** |
| **16K/1K C=1** | TTFT P50 / 步时 / 稳态吞吐 | `1659.5 ms` / `28.56 ms` / `136.8 tok/s` | **`1497.7 ms`** / **`26.73 ms`** / **`146.2 tok/s`** | **TTFT -9.8% / 步时 -6.4% / 吞吐 +6.9%** |
| **128K90 C=12（Stock 达标上限）** | 步时 / 稳态 TPOT / 满批吞吐 | `60.85 ms` / `17.48 ms` / `686.7 tok/s` | **`55.40 ms`** / **`16.23 ms`** / **`739.3 tok/s`** | **步时 -8.9% / 吞吐 +7.7%** |
| **128K90 C=16（Opt 达标上限）** | 步时 / 稳态 TPOT / 满批吞吐 | `68.65 ms` / `20.96 ms` *(超限)* / `763.4 tok/s` | **`62.49 ms`** / **`18.66 ms`**（达标） / **`857.3 tok/s`** | **同并发吞吐 +12.3%；达标点吞吐（C=12 → 16） `686.7 → 857.3 tok/s` (`+24.9%`)** |
| **128K90 C=24** | 步时 / 稳态 TPOT / 满批吞吐 | `90.01 ms` / `26.04 ms` / `921.5 tok/s` | **`82.91 ms`** / **`23.54 ms`** / **`1019.3 tok/s`** | **步时 -7.9% / 吞吐 +10.6%** |
| **`2K/200 C=32`** | TTFT P99 / TPOT P99 (P50) / 输出吞吐 | `6871.3 ms` / `43.77 (20.99) ms` / `541.5 tok/s` | **`6470.7 ms`** / **`42.65 (19.51) ms`** / **`592.6 tok/s`** | **TTFT P99 -5.8% / TPOT P99 -2.6% (P50 -7.1%) / 吞吐 +9.4%** |

---

### 3.2 全层级精度与业务回归结果（Final `63c8738fc`）

- **L1 算子精度**。SwiGLU 9 组、GatedRMSNorm 18 组、AddRMSNorm 7 组均通过，详见第 2.2 节。
- **L2/L3 严格贪心逐 token 校验**：4-die 与 2-die 在 `mbt=32768` 下均通过 **5/5 短提示（32/32）+ 3/3 长上下文（8K/16K/128K90 16/16）100% 逐 token 零误差**。
- **L4 GPQA Diamond 业务精度回归**（4-die，198 题 × 4 种子 = 792 配对，`max_tokens=131072`，`concurrency=96`，Model Card Thinking Mode 推荐采样参数 `T=1.0, top_p=0.95, top_k=20, reasoning_effort=xhigh`）：

| 版本 | 正确题数 / 总对数 | 准确率 | 错误 / 解析失败 / 截断 | 总输出 Token | 端到端耗时 | 端到端吞吐 |
|---|---:|---:|---:|---:|---:|---:|
| Stock (`4ec488863`) | `713 / 792` | `90.03%` | `0 / 6 / 2` | `11,853,751` | `6248.0 s` | `1897.2 tok/s` |
| **Final (`63c8738fc`)** | **`715 / 792`** | **`90.28%` (`+0.25 pp`)** | **`0 / 3 / 2`** | `11,889,003` | **`5661.5 s` (`-586.5 s`)** | **`2100.0 tok/s` (`+10.7%`)** |

> 按题目聚类自助法得到的准确率差值 95% 置信区间为 `[-1.52, +2.02]` 个百分点。点估计提高 0.25 个百分点，区间包含零，现有结果无法排除小幅下降。实测端到端吞吐提高 10.7%。详见 [`gpqa_diamond/baseline_4die/baseline_4die_summary.json`](gpqa_diamond/baseline_4die/baseline_4die_summary.json)、[`gpqa_diamond/candidate_4die_v2/candidate_4die_v2_summary.json`](gpqa_diamond/candidate_4die_v2/candidate_4die_v2_summary.json) 和 [`gpqa_diamond/verify_accuracy_v2.json`](gpqa_diamond/verify_accuracy_v2.json)。

---

### 3.3 PD 分离测试（2K/200，2P2D 优化版）

本次使用的脚本为 [`pd_2k200/run_pd_bench.py`](pd_2k200/run_pd_bench.py)（`MooncakeConnectorV2`, `use_ascend_direct=True`，混合 GDN + INT8-KV 下验证外部 KV 命中率 `100.0%`，`errors=0`）。

- **2P2D（2die P `8,9` + 2die D `10,11`）[8 组参数寻优](pd_2k200/2p2d/)结论**：
  - `2K/200` 在 2P2D 下显著偏 **Prefill-bound**（Decode 侧仅需处理 15～20 并发，TPOT P99 稳定在 `<16 ms`）。
  - `pmbt=32768` 批过大导致 Decode 饥饿；`pmbt=4096` 损失 GEMM 密度；`mtp=5` 拖慢 TPOT 至 `20.1 ms`；开启 `use_layerwise=True` 可掩盖逐层 KV 推送开销。
  - **2P2D 胜出配置**：`pmbt=8192 + dmbt=2048 + max_num_seqs=128 + mtp=3 + prefill --enforce-eager + use_layerwise=True`。
- **2P2D 优化版（`63c8738fc`）3-repeat 中位数**（[`pd_2k200/2p2d/final_opt/summary.json`](pd_2k200/2p2d/final_opt/summary.json)）：

| 拓扑 / 并发 | TTFT P50 (ms) | TTFT P99 (ms) | TPOT P99 (ms) | Output 吞吐 (tok/s) | 混部参考与差异 |
|---|---:|---:|---:|---:|---|
| 2P2D `C=32` | `3049.0` | `5518.4` | **`15.56`** | `789.8` | 同并发的 2-die 混部为 42.65 ms，两者使用的 die 数不同。 |
| 2P2D `C=64` | `5728.3` | `10829.8` | **`15.23`** | `962.8` | 同为 4-die、并发 64。相较混部，TPOT P99 降低 67.4%，TTFT P99 从 7.7 s 增至 10.8 s。 |
| 2P2D `C=96` | `8483.1` | `16208.6` | **`15.16`** | **`1029.0`** | 本表缺少同并发混部对照。 |

---

## 四、实验中未采用的方案

1. **2-pass Cascade QFA INT8**：12K 后缀固定开销下界达 `717 μs`，拆为两趟（`705+717=1422 μs`）反慢于单趟（`1088 μs`）。
2. **Triton `GDN RecoverSSM`（`--use-replayssm`）**：单测 `221 μs` 显著慢于原生 `fla_npu.recurrent_gated_delta_rule`（`147 μs`，已达 HBM 带宽 81%）。
3. **CANN `npu_mm_all_reduce_base` W8A8**：CANN 9.3.0.P253 报错 `ascend910_93` 未注册 `MatmulAllReduce_72`。
4. **融合 `npu_mm_reduce_scatter_base`**。TP=4 测试中归约顺序导致 1 BF16 ULP 偏差。TP=2 在部分动态长度下出现编译和工作区停顿，最终自适应 SP 入口统一使用量化矩阵乘和 ReduceScatter。
5. **Triton 融合动态量化**。Wave 1 测试在倒数计算和舍入边界观察到 1 ULP 偏差。Wave 2 使用 3 个 AscendC 算子，在第 2.2 节列出的测试中均与参考输出一致。

---

## 五、PD 测试范围

截至本次测试记录，2P2D 已完成优化版的三轮正式测试。4P4D 调参受到设备占用限制，尚缺 4P4D 优化版、2P2D Stock 和 4P4D Stock 的正式结果。后续需要在各拓扑内固定参数、并发和采样方式，分别比较基线和优化版。第 3.3 节的混部数据只用于观察不同部署方式下的延迟与吞吐。

## 六、核对代码与重放补丁

已归档的 [5 个分项补丁](patches_v2/) 和 [统一补丁](patches_v2/all_changes_unified.patch) 可直接下载。若需重新生成，在包含这 5 个提交的仓库根目录执行下面的命令。固定基线和最后一个优化提交，可排除分支后续的文档提交。`git format-patch` 导出的 5 个补丁与 [`patches_v2/`](patches_v2/) 归档一致。统一补丁也可直接由两个提交的差异生成。

```bash
base=4ec488863837a0b4562a6217c302c3fa96652d9f
opt=63c8738fc9a3ac2bc9bb4825a51d11d205021b68
git log --reverse --format='%h %s' "$base..$opt"
git diff --shortstat "$base" "$opt"
git diff --name-status "$base" "$opt"

out=$(mktemp -d)
git format-patch -o "$out" "$base..$opt"
git diff "$base" "$opt" > "$out/all_changes_unified.patch"
```

以下两种方法任选一种，在同一终端中沿用上面的变量。两者都从基线创建独立工作树。若需保留原始提交 ID，直接使用 `git worktree add --detach "$out/source" "$opt"` 即可。

**方法 A，逐个重放 5 个提交。** `git am` 保留作者和提交说明，提交者和提交时间可能变化。最后一条命令核对重放后的文件树。

```bash
git worktree add --detach "$out/series" "$base"
git -C "$out/series" am "$out"/000*.patch
git -C "$out/series" diff --exit-code "$opt" HEAD
```

**方法 B，应用统一补丁并回滚。** 第一组检查确认应用后的文件树与优化版本一致，第二组检查确认反向应用后恢复基线。

```bash
git worktree add --detach "$out/unified" "$base"
git -C "$out/unified" apply --index "$out/all_changes_unified.patch"
git -C "$out/unified" diff --cached --exit-code "$opt"
git -C "$out/unified" apply --index -R "$out/all_changes_unified.patch"
git -C "$out/unified" diff --cached --exit-code "$base"
```

核对完毕后可用 `git worktree remove "$out/series"` 或 `git worktree remove "$out/unified"` 移除对应的干净工作树。导出的补丁保留在 `$out` 中。
