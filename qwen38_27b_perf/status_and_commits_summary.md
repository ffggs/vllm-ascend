# Qwen3.8-27B W8A8C8 昇腾 A3 性能优化当前状态与 Commit 收益总览

> **文档日期**：2026-12-24  
> **目标模型**：`/mnt/weight/Qwen3.8-27B-w8a8c8`（`Eco-Tech/Qwen3.8-27B-W8A8C8`，`--quantization ascend --kv-cache-dtype int8`，MTP-3）  
> **硬件平台**：Atlas 800I A3（`A3-syn-21`，`Ascend910_9382`）  
> **代码基线与当前交付 HEAD**：
> - `vllm`：`4cc0dd4cb95e`（零修改，工作区干净）
> - `vllm-ascend` 基线（Stock）：`4ec488863837a0b4562a6217c302c3fa96652d9f`（`v0.35.0rc1`）
> - `vllm-ascend` 优化分支：`opt/qwen38-27b-w8a8c8` @ **`63c8738fc9a3ac2bc9bb4825a51d11d205021b68`**
> - **提交规范**：全部按优化方向合并为 **5 个逻辑 Commit**，Author/Committer 统一为 `zhangshuai404 <451894026@qq.com>`，补丁已归档至 [patches_v2/](file:///mnt/share_space/zhangshuai/my-complex-task/qwen/qwen27/patches_v2/)。

---

## 一、当前项目整体状态

| 工作模块 | 状态 | 核心结论与产物路径 |
|---|---|---|
| **Wave 1 框架与通信优化（Commit 1～4，`b5d9af56f`）** | ✅ 已完成并双拓扑终验 | 4-die & 2-die 严格 0-ULP，Decode Kernel 启动 `-501 次/步 (-23.1%)`，[review.md](file:///mnt/share_space/zhangshuai/my-complex-task/qwen/qwen27/docs/review.md) |
| **Wave 2 定制 AscendC 算子 + 参数调优（Commit 5，`63c8738fc`）** | ✅ 已完成并双拓扑终验 | 3 个 CANN/Triton 源码级 0-ULP AscendC 融合算子（`0/>500M` 零误差）+ `mbt=32768` 双拓扑重标基线与终验，[l1_0ulp_results.txt](file:///mnt/share_space/zhangshuai/my-complex-task/qwen/qwen27/custom_ops_v2/l1_0ulp_results.txt) |
| **混部 Colocated `2K/200` 高并发对比（2-die C=32 / 4-die C=64）** | ✅ 已完成 | 4-die 吞吐 `+9.9%` / TPOT P99 `-19.6%`；2-die 吞吐 `+9.4%` / TTFT P99 `-5.8%` |
| **4-die GPQA Diamond L4 业务精度回归（`63c8738fc`）** | ✅ 已完成 | 198×4=792 对，`90.28%` vs Stock `90.03%`（`+0.25 pp`，`errors=0`），端到端吞吐 `1897.2 → 2100.0 tok/s`（**`+10.7%`**），[verify_accuracy_v2.json](file:///mnt/share_space/zhangshuai/my-complex-task/qwen/qwen27/gpqa_diamond/verify_accuracy_v2.json) |
| **PD 分离 `2K/200`：2P2D 寻优（8 组）+ 优化版 3-repeat** | ✅ 已完成 | `MooncakeConnectorV2` (`use_ascend_direct=True`, `use_layerwise=True`)，外部 KV 命中 `100.0%`，C=32/64/96 均实现 TPOT P99 `15.16–15.56 ms`，[2p2d/final_opt/summary.json](file:///mnt/share_space/zhangshuai/my-complex-task/qwen/qwen27/pd_2k200/2p2d/final_opt/summary.json) |
| **PD 分离 `2K/200`：4P4D 寻优 + 4P4D 优化版 + 2P2D/4P4D Stock 基线** | ⏸️ **外部占卡阻塞** | NPU 4～7（die `8..15`）已被外部容器 `VLLM::Worker_TP`（Host PID `2461240..2461248`，`56.7 GB/die`）占满，待卡释放后立即继续 |

---

## 二、重点总结：5 个 Commit 的优化方向、机制与实测收益

基于 `vllm-ascend@4ec488863` 的全部代码优化按技术方向整理为 **5 个独立可审阅的 Commit**（总计改动 39 个文件，`+2700 / -78` 行；其中前 4 个为 Python/Triton 框架与通信优化，第 5 个包含 3 个自研 0-ULP AscendC 算子 C++ 实现与接入）。

### 2.1 5-Commit 总览表

| # | Commit SHA | 优化方向 | 改动规模 | 核心优化内容 | 关键算子/阶段收益（4-die / 2-die） | 精度保证 |
|---:|---|---|---:|---|---|---|
| **1** | `70e40adb0` | **词表头与 MTP 贪心草稿通信优化** | 2 文件 `+143/-1` | `lm_head` 权重 `FRACTAL_NZ` 加速 + MTP 贪心草稿本地 TP `ArgMax` | Decode `lm_head` `-0.36/-0.33 ms`，`hcom_allGather` `-0.59/-0.44 ms`（合计 **`~0.8–0.9 ms/步`**） | 严格 0-ULP |
| **2** | `6932396ca` | **Norm / RoPE / GDN 冗余计算与图外开销消除** | 4 文件 `+192/-46` | 预缓存 `GemmaRMSNorm (1+w)`、mRoPE `positions` 直接传入、48 层 GDN 共享 `DynamicQuant`、GDN 每步索引提升 | Decode **`-332` 次 Kernel/步**、**`-2.0~2.1 ms/步`**；16K Prefill `-96` 次 `DynamicQuant`、**`-28 ms`** | 严格 0-ULP |
| **3** | `d5fbf544c` | **QFA INT8 访存与写回融合** | 2 文件 `+137/-9` | 三合一 Triton 算子 `scatter_kv_and_descale` 合并 KV/descale PA_NZ 写回 + `quant_flash_attn` 原地输出 `out=` | Decode `-40` 次 Triton 启动（`-0.32/-0.26 ms`）+ 消除 13 次 QFA 后 `TensorMove` | 严格 0-ULP |
| **4** | `b5d9af56f` | **TP 原地通信与 Prefill 自适应序列并行（SP）** | 5 文件 `+395/-3` | `RowParallelLinear` / `Embedding` 原地 AllReduce + 大预填充（`4096≤T≤16384`）位等价自适应 SP（INT8 AllGather + RS） | Decode `TensorMove` `157→4`（**`-1.14/-1.22 ms/步`**）；16K Prefill `TensorMove -28.9 ms`、通信净省 `34.5 ms`、Norm/DQ 省 `49.6 ms`，**16K TTFT `-11.8% / -12.0%`** | 严格 0-ULP |
| **5** | `63c8738fc` | **CANN 源码级 0-ULP 定制 AscendC 融合量化算子 + GDN 合并去转置** | 33 文件 `+1833/-19` | 3 个自研 AscendC 融合动态量化算子（SwiGLU+DQ、GatedRMSNorm+DQ、AddRMSNorm+DQ）+ GDN 3D `index_copy_(0)` 去 192 次转置 + SP `QuantizedActivation` + `mbt=32768` 峰值显存与 0-ULP 守卫 | Decode 步时再降 **`-0.51 ~ -3.07 ms/步`**（4-die 8K 突破 `<20 ms/步`，128K90 C=32 `63.50→61.61 ms`，2-die C=16 `64.53→62.49 ms`）；16K Prefill 再降 **`-20.6 ms`**；2-die `mbt=32768` OOM 告警归零 | **L1 34/34 形状 `0/>500M` 0-ULP** + GPQA 90.28% |

---

### 2.2 逐 Commit 深度拆解

#### Commit 1：`70e40adb0` — `lm_head` FRACTAL_NZ 加速与 MTP 贪心草稿本地 TP ArgMax
- **提交信息**：`perf(ascend): accelerate lm_head with bit-exact FRACTAL_NZ and local TP argmax for greedy MTP draft`
- **改动文件**：`vllm_ascend/ops/vocab_parallel_embedding.py`、`vllm_ascend/spec_decode/target_dependent_ar/speculator.py`
- **优化痛点与方案**：
  1. **Target + 4 步 MTP Draft 的 `lm_head` 均为大词表 BF16 GEMM（`N=248320/TP`）**：原始使用 ND 格式权重走 `MatMulV2`，访存效率偏低。将其在加载后预转为昇腾原生 `FRACTAL_NZ` 布局并走 `F.linear`，实现位等价（0-ULP）加速。
  2. **MTP 贪心草稿采样每次均做全词表（`248320`）BF16 `AllGather`**：改为各 TP rank 先在本地分片执行 `ArgMaxWithValue`（仅通信 `B × 1` 个标量值与索引），彻底消除 4 步草稿的全词表 BF16 `AllGather`。
- **实测证据（128K90 Decode Profiler）**：
  - `lm_head` 100% 命中 `FRACTAL_NZ`（5/5 次/步，ND 降为 0）：4-die `3.053 → 2.694 ms`（**`-0.359 ms/步`**），2-die `5.140 → 4.806 ms`（**`-0.334 ms/步`**）。
  - `hcom_allGather_`：4-die `1.103 → 0.518 ms`（**`-0.585 ms/步`**），2-die `0.771 → 0.335 ms`（**`-0.436 ms/步`**）。
  - **阶段端到端收益（P1 vs Stock，4-die `128K90 C=32`）**：单步 `67.67 → 67.01 ms`，满批吞吐 `1601.5 → 1674.7 tok/s`（**`+4.6%`**），稳态 TPOT `19.98 → 19.11 ms`。

#### Commit 2：`6932396ca` — GemmaRMSNorm / mRoPE 预缓存、GDN 共享量化与每步索引提升
- **提交信息**：`perf(ascend): pre-cache GemmaRMSNorm/mRoPE, share GDN dynamic quant, and hoist GDN per-step indices`
- **改动文件**：`vllm_ascend/ops/layernorm.py`、`vllm_ascend/models/common/ops/fused_norm_quant.py`、`vllm_ascend/attention/gdn.py`、`vllm_ascend/patch/worker/patch_qwen3_5.py`
- **优化痛点与方案**：
  1. **`AscendGemmaRMSNorm` 每次前向动态计算 `1 + w`**：预缓存 `1+w` 常量，单步消除 **167 次 `Add`**。
  2. **`split_qkv_rmsnorm_mrope` 每层先对 `cos_sin_cache` 执行 `Index`/`IndexCheck`**：改为直接传入 `positions` 与 `weight_offset=1.0`（注意核内 `GATHER_CACHE=True` 路径已包含 `+1.0` BF16 舍入，避免重复偏移），单步消除 **40 次 `Index/IndexCheck`**。
  3. **48 层 GDN 层内 `in_proj_qkvz` 与 `in_proj_ba` 对同一份归一化输出重复执行两次 `npu_dynamic_quant`**：共享 `QuantizedActivation`（`ascend_shared_dynamic_quant_int8`），每步消除 **48 次 `DynamicQuant`**（Prefill 16K 消除 96 次）。
  4. **48 层 GDN 每层独立执行 conv/state 索引切片与 `int32` 转换**：提升为每步一次预计算，单步消除 **77 次 `Slice`**。
- **实测证据（Profiler）**：
  - Decode 单步累计减少 **332 次 Kernel 启动**：`Add` `-0.318/-0.326 ms`、`Index+IndexCheck` `-1.042/-0.936 ms`、`DynamicQuant` `-0.450/-0.346 ms`、`Slice` `-0.300/-0.300 ms`，合计节省 **`~2.11 ms/步`（4-die）/ `~1.91 ms/步`（2-die）**。
  - 16K Prefill：`DynamicQuant` 耗时 `46.57 → 25.24 ms`（**`-21.33 ms`**），`Index+IndexCheck` `6.51 → 0.14 ms`（**`-6.37 ms`**）。

#### Commit 3：`d5fbf544c` — QFA INT8 PA_NZ 三合一写回融合与原地输出
- **提交信息**：`perf(ascend): fuse QFA INT8 PA_NZ KV/descale scatter and write quant_flash_attn output in place`
- **改动文件**：`vllm_ascend/ops/triton/qfa_kv_scatter.py`（新增）、`vllm_ascend/attention/attention_int8_gqa.py`
- **优化痛点与方案**：
  1. **16 层 QFA（INT8 KV Cache，PA_NZ 格式）原本拆分为 3 个独立 Triton Scatter（K payload + V payload + K descale）**：合并为单个 `_scatter_kv_and_descale_kernel`，单次加载 slot mapping 同步完成 KV 与 descale 写回，消除 **40 次 Triton 启动/步**。
  2. **`quant_flash_attn` 输出先写入临时张量再 `TensorMove` 拷贝至 `output`**：直接传入 `out=(out_slice, empty_lse)` 原地写回，彻底消除 **13 次 QFA 后 `TensorMove`**。
- **实测证据（Profiler + P3 端到端）**：
  - Scatter 耗时：4-die `0.506 → 0.182 ms`（**`-0.324 ms/步`**），2-die `0.465 → 0.202 ms`（**`-0.263 ms/步`**）；QFA 后 `TensorMove` `13.0 → 0.0`。
  - **Commit 1+2+3 累加端到端收益（P3 vs Stock）**：
    - 4-die：`8K C=1` 步时 `21.51 → 20.50 ms`（`-4.7%`）；`128K90 C=32` 步时 `67.67 → 64.44 ms`（`-4.8%`），满批吞吐 `1601.5 → 1715.2 tok/s`（**`+7.1%`**）。
    - 2-die：`8K C=1` 步时 `28.20 → 27.07 ms`（`-4.0%`）；`128K90 C=16` 步时 `68.18 → 65.59 ms`（`-3.8%`），稳态 TPOT `20.93 → 19.67 ms`（**首次进入 `≤20 ms` SLA 达标区间**）。

#### Commit 4：`b5d9af56f` — RowParallel / Embedding 原地 AllReduce 与大预填充位等价自适应 SP
- **提交信息**：`perf(ascend): eliminate row-linear/embedding AllReduce copies and add bit-exact adaptive prefill SP with INT8 AllGather/MMRS`
- **改动文件**：`vllm_ascend/ops/linear.py`、`vllm_ascend/ops/linear_op.py`、`vllm_ascend/ops/register_custom_ops.py`、`vllm_ascend/ops/vocab_parallel_embedding.py`、`vllm_ascend/patch/worker/patch_qwen3_5.py`
- **优化痛点与方案**：
  1. **每次 `RowParallelLinear` 与 `VocabParallelEmbedding` 在 TP `AllReduce` 前后引入额外 `TensorMove` 缓冲拷贝**：改为原地 `AllReduce` 路径，Decode 单步减少 **140 次 `TensorMove`**，16K Prefill 减少 **298 次 `TensorMove`**。
  2. **长 Prefill 阶段各 TP rank 重复计算全部 Token 的 Norm / DynamicQuant 且使用全量 BF16 `AllReduce`**：在 `T ≥ 4096` 启用**自适应序列并行（SP）**——各卡仅对 `T/TP` 分片做 Norm 与动态量化，再用通信量减半的 **INT8 `AllGather`** 广播量化激活，行线性层输出走 `ReduceScatter`（严格位等价于确定性 AllReduce）。
- **实测证据（Profiler + Wave 1 终验 `b5d9af56f`）**：
  - Decode `TensorMove`（含 Commit 3）：`157 → 4`（**`-97.5%`**，4-die **`-1.140 ms/步`**，2-die **`-1.223 ms/步`**）；Decode 每步总 Kernel 启动量较 Stock 精确减少 **`501 次/步`（`2167 → 1666`，`-23.1%`）**。
  - 16K Prefill（4-die）：`TensorMove` `29.46 → 0.57 ms`（**`-28.90 ms`**）；`AllReduce` `207.55 → 35.85 ms`（`-171.70 ms`），由 `ReduceScatter (+94.57 ms)` + `INT8 AllGather (+42.67 ms)` 替代实现**通信净省 `34.46 ms`**；叠加 SP 分片使 `AddRmsNormDynamicQuant` 降 **`-28.26 ms`**（`48.65 → 20.39 ms`）。
  - **端到端收益（P4 → Wave 1 Final `b5d9af56f`）**：
    - 4-die：`16K TTFT` `1137.6 → 1003.1 ms`（**`-11.8%`**），`8K TTFT` `615.7 → 555.0 ms`（**`-9.9%`**）；`128K90 C=32` 满批吞吐 `1601.5 → 1813.6 tok/s`（**`+13.2%`**），稳态 TPOT `19.98 → 17.64 ms`。
    - 2-die：`16K TTFT` `1663.1 → 1463.3 ms`（**`-12.0%`**），`8K TTFT` `825.0 → 749.1 ms`（**`-9.2%`**）；`128K90` 达标并发从 `C=12 (711.3 tok/s)` 跃升至 **`C=16 (837.3 tok/s @ 19.11 ms)`（`+17.7%` 容量跃升）**。

#### Commit 5：`63c8738fc` — 3 个 CANN/Triton 源码级 0-ULP 定制 AscendC 融合算子 + GDN 去转置 + `mbt=32768` 稳定化
- **提交信息**：`perf(ascend): add 0-ULP AscendC fused dynamic-quant ops (SwiGLU, GatedRMSNorm, AddRMSNorm) and eliminate GDN merge transposes`
- **改动文件**：`csrc/kernels/{swiglu,gated_rmsnorm,add_rms_norm}_bf16_dynamic_quant/`（3 套完整 AscendC OpHost + OpKernel + TorchAdaptor）、`csrc/{build_aclnn.sh,torch_binding.cpp,torch_binding_meta.cpp}`、`vllm_ascend/attention/gdn.py`、`vllm_ascend/ops/linear.py`、`vllm_ascend/patch/worker/patch_qwen3_5.py`
- **攻克的核心技术难题（为什么必须自研 AscendC 而不能用 Triton/内置融合）**：
  - Wave 1 阶段发现：CANN 内置 `npu_swiglu_quant` 仅支持 `last_dim ≤ 8192`（本模型 TP4/TP2 为 `8704/17408`）；而 Triton 融合算子在 `vrec` / 舍入边界与 CANN `npu_dynamic_quant` 存在 `0.0006%–0.004%` 1-ULP 偏差，无法通过严格贪心零误差门禁。
  - Wave 2 直接参考 CANN 算子源码并对 Triton-Ascend 产物 `_layer_norm_fwd_1pass_kernel_npu.npubin` 进行 `llvm-objdump` 反汇编，实现 **3 个逐 bit 0-ULP 的 AscendC 融合算子**：
    1. **`swiglu_bf16_dynamic_quant`**（全模型 65 层 MLP）：单核融合 `SwiGLU + per-token INT8 DynamicQuant`，直接支持 `H=8704 / 17408`，通过 `direct_register_custom_op` 注册 Python `fake_impl` 完美保留 Dynamo `SymInt` 动态图捕获。
    2. **`gated_rmsnorm_bf16_dynamic_quant`**（48 层 GDN 输出头归一化 + 门控 + 动态量化，门控开启范围 `M ≤ 2048`）：反汇编确认 Triton-Ascend 将 `z * tl.sigmoid(z)` 编译为单条 `VDIV.f32 z / (1 + exp(-z))` 指令而非乘法倒数；精准对齐该指令后误差从 `1/1.5M` 降至 **`0 / 50,331,648`**，且性能进一步提速至 **3.8x**。
    3. **`add_rms_norm_bf16_dynamic_quant`**（48 层 GDN `input_layernorm` + 共享动态量化）：精准复现 CANN `KernelAddRmsNormSingleN (M ≤ 48)` 回读 BF16 残差与 `KernelAddRmsNorm (M > 48)` 保持 FP32 累加的两条路径，实现全尺寸 `M=1..16384` **`0 / 84M`** 零误差。
  - **配套系统级优化与稳定性修复**：
    4. **GDN 混合步合并去转置**：将 4D `index_copy_(1)` 替换为 3D `index_copy_(0)`，单步消除 **192 次 `Transpose` Kernel 启动**。
    5. **`row_linear_w8a8_sp_rs` 支持 `QuantizedActivation`**，避免自适应 SP 路径中的冗余重定量化。
    6. **`max_num_batched_tokens=32768` 严苛工况下 0-ULP 与 0-OOM 修复**：将自适应 Prefill SP 上界收口至 `T ≤ 16384`（`T > 16384` 回退标准前向仍全量激活 3 个 AscendC 算子），消除 `128K90` 下 `T=31616` 的贪心漂移与 2-die 峰值显存抖动；关闭 `use_fused_mmrs`、及时 `del gate_up/qa_full/act` 并对 `M > 2048` 的 GDN `npu_dynamic_quant` 按 4096 行分块，使 2-die `128K90` 与 `2K/200` 的 `NPUCachingAllocator OOM` 碎片整理告警从 12 次（15–20s 卡顿）降为 **0 次**。
- **L1 算子单测证据（34/34 形状全部 `mis=0, s_max=0.00e+00`，覆盖 >5 亿元素）**：

| 自研 AscendC 融合算子 | 测试场景与形状 | Ref 耗时 (μs) | Opt 耗时 (μs) | 加速比 | 全模型理论节省 | 0-ULP 校验 |
|---|---|---:|---:|---:|---:|---|
| `swiglu_bf16_dynamic_quant` (65L) | Decode `M=1..320, H=8704/17408` | `47.1–49.3` | **`23.3–24.4`** | **1.93x–2.11x** | **`+1.48 ~ +1.68 ms/步`** | `mis=0` (9/9) |
| `swiglu_bf16_dynamic_quant` (65L) | 16K Prefill `M=16384, H=8704` (TP4) | `550.8` | **`392.2`** | **1.40x** | **`+10.31 ms`** | `mis=0` |
| `swiglu_bf16_dynamic_quant` (65L) | 16K Prefill `M=16384, H=17408` (TP2) | `1123.7` | **`678.0`** | **1.66x** | **`+28.98 ms`** | `mis=0` |
| `gated_rmsnorm_bf16_dynamic_quant` (48L) | Decode `M=1..1435, H=12/24` (FP32/BF16 w) | `135.9–139.0` | **`35.3–37.3`** | **3.67x–3.89x** | **`+4.77 ~ +4.95 ms/步`** | `mis=0` (18/18) |
| `add_rms_norm_bf16_dynamic_quant` (48L) | Decode `M=1..320, D=5120` | `61.4–63.8` | **`40.1–40.7`** | **1.51x–1.58x** | **`+0.99 ~ +1.13 ms/步`** | `mis=0` (7/7) |
| `add_rms_norm_bf16_dynamic_quant` (48L) | 16K Prefill `M=16384, D=5120` | `884.7` | **`599.4`** | **1.48x** | **`+13.69 ms`** | `mis=0` |

- **Commit 5 相对 Wave 1 (`b5d9af56f`) 的端到端净增量收益**：
  - 4-die：`8K C=1` 步时 `20.31 → 19.80 ms`（`-0.51 ms`，**突破 `<20 ms/步`**）；`16K TTFT` `1003.1 → 982.5 ms`（**`-20.6 ms`**）；`128K90 C=32` 步时 `63.50 → 61.61 ms`（**再降 `-1.89 ms`**）；`128K90 C=48` 步时 `91.61 → 88.54 ms`（**再降 `-3.07 ms`**）。
  - 2-die：`8K C=1` 步时 `26.85 → 26.52 ms`（`-0.33 ms`）；`128K90 C=16` 步时 `64.53 → 62.49 ms`（**再降 `-2.04 ms`**，满批吞吐 `837.3 → 857.3 tok/s`）；`128K90 C=24` 步时 `85.38 → 82.91 ms`（**再降 `-2.47 ms`**，满批吞吐 `972.8 → 1019.3 tok/s`，**2 die 突破 1000+ tok/s**）。

---

### 2.3 全程分阶段演进曲线（Stock → Commit 1～4 → Commit 5）

| 阶段 / 版本 | 4-die `8K C=1` step (ms) | 4-die `16K` TTFT (ms) | 4-die `128K90 C=32` step / 吞吐 | 2-die `16K` TTFT (ms) | 2-die `128K90 C=16` step / 吞吐 |
|---|---:|---:|---:|---:|---:|
| Tuned Stock (`4ec488863`, `mbt=16384`) | 21.51 | 1137.6 | 67.67 ms / 1601.5 tok/s | 1663.1 | 68.18 ms / 764.3 tok/s (超限) |
| + Commit 1（P1: `lm_head` NZ + Local ArgMax） | 21.52 | 1144.3 | 67.01 ms / 1674.7 tok/s | 1662.3 | 68.31 ms / 782.3 tok/s (超限) |
| + Commit 2 & 3（P3: Norm/GDN/QFA 7 项） | 20.50 | 1117.9 | 64.44 ms / 1715.2 tok/s | 1641.2 | 65.59 ms / 813.6 tok/s (**达标**) |
| + Commit 4 部分（P4: 原地 AR + GDN Hoist） | 20.65 | 1073.9 | 63.19 ms / 1765.2 tok/s | 1611.4 | 64.28 ms / 843.9 tok/s (**达标**) |
| **Wave 1 Final（`b5d9af56f`，Commit 1～4，`mbt=16384`）** | **20.31** | **1003.1** | **63.50 ms / 1813.6 tok/s** | **1463.3** | **64.53 ms / 837.3 tok/s** |
| *对比基准：独立引擎全开（12 项实验，含 1-ULP 漂移）* | — | — | — | *1816.2* | *65.93 ms / 720.0 tok/s* |
| Tuned Stock v2（`4ec488863`，`mbt=32768`） | 21.78 | 1138.0 | 67.41 ms / 1699.3 tok/s | 1659.5 | 68.65 ms / 763.4 tok/s (超限) |
| **Wave 2 Final（`63c8738fc`，Commit 1～5，`mbt=32768`）** | **19.80** | **982.5** | **61.61 ms / 1862.7 tok/s** | **1497.7** | **62.49 ms / 857.3 tok/s** |

---

## 三、最终交付版（`63c8738fc`）全场景实测收益汇总

### 3.1 混部 Colocated（`max_num_batched_tokens=32768`，同参数 Stock vs Final `63c8738fc`）

#### 4-die（TP=4，Phy-ID `12,13,14,15`）
证据：[c8_4die_v2/stock/tuned.json](file:///mnt/share_space/zhangshuai/my-complex-task/qwen/qwen27/c8_4die_v2/stock/tuned.json) vs [c8_4die_v2/vllm_port/final/optimized.json](file:///mnt/share_space/zhangshuai/my-complex-task/qwen/qwen27/c8_4die_v2/vllm_port/final/optimized.json)

| 负载场景 | 关键指标 | Stock (`4ec488863`) | Final (`63c8738fc`) | 实测提升 |
|---|---|---:|---:|---:|
| **8K/1K C=1** | TTFT P50 / 步时 / 稳态吞吐 | `612.2 ms` / `21.78 ms` / `175.0 tok/s` | **`548.8 ms`** / **`19.80 ms`** / **`192.5 tok/s`** | **TTFT -10.4% / 步时 -9.1% / 吞吐 +10.0%** |
| **16K/1K C=1** | TTFT P50 / 步时 / 稳态吞吐 | `1138.0 ms` / `21.88 ms` / `169.5 tok/s` | **`982.5 ms`** / **`19.90 ms`** / **`185.2 tok/s`** | **TTFT -13.7% / 步时 -9.0% / 吞吐 +9.3%** |
| **128K90 C=16** | 步时 / 稳态 TPOT / 满批吞吐 | `46.98 ms` / `13.35 ms` / `1198.9 tok/s` | **`41.81 ms`** / **`11.89 ms`** / **`1345.8 tok/s`** | **步时 -11.0% / TPOT -10.9% / 吞吐 +12.3%** |
| **128K90 C=32（SLA 达标点）** | TTFT P50 / 步时 / 稳态 TPOT / 满批吞吐 | `29319 ms` / `67.41 ms` / `18.83 ms` / `1699.3 tok/s` | **`27992 ms`** / **`61.61 ms`** / **`17.18 ms`** / **`1862.7 tok/s`** | **TTFT -4.5% / 步时 -8.6% / TPOT -8.8% / 吞吐 +9.6%** |
| **128K90 C=48** | 步时 / 稳态 TPOT / 满批吞吐 | `96.90 ms` / `27.70 ms` / `1732.6 tok/s` | **`88.54 ms`** / **`25.41 ms`** / **`1889.0 tok/s`** | **步时 -8.6% / 吞吐 +9.0%** |
| **`2K/200 C=64`** | TTFT P99 / TPOT P99 / 输出吞吐 | `8196.6 ms` / `58.12 ms` / `952.8 tok/s` | **`7704.8 ms`** / **`46.74 ms`** / **`1047.5 tok/s`** | **TTFT P99 -6.0% / TPOT P99 -19.6% / 吞吐 +9.9%** |

#### 2-die（TP=2，Phy-ID `12,13`）
证据：[c8_2die_v2/stock/tuned.json](file:///mnt/share_space/zhangshuai/my-complex-task/qwen/qwen27/c8_2die_v2/stock/tuned.json) vs [c8_2die_v2/vllm_port/final/optimized.json](file:///mnt/share_space/zhangshuai/my-complex-task/qwen/qwen27/c8_2die_v2/vllm_port/final/optimized.json)

| 负载场景 | 关键指标 | Stock (`4ec488863`) | Final (`63c8738fc`) | 实测提升 |
|---|---|---:|---:|---:|
| **8K/1K C=1** | TTFT P50 / 步时 / 稳态吞吐 | `812.6 ms` / `28.32 ms` / `131.8 tok/s` | **`751.7 ms`** / **`26.52 ms`** / **`140.5 tok/s`** | **TTFT -7.5% / 步时 -6.4% / 吞吐 +6.6%** |
| **16K/1K C=1** | TTFT P50 / 步时 / 稳态吞吐 | `1659.5 ms` / `28.56 ms` / `136.8 tok/s` | **`1497.7 ms`** / **`26.73 ms`** / **`146.2 tok/s`** | **TTFT -9.8% / 步时 -6.4% / 吞吐 +6.9%** |
| **128K90 C=12（Stock 达标上限）** | 步时 / 稳态 TPOT / 满批吞吐 | `60.85 ms` / `17.48 ms` / `686.7 tok/s` | **`55.40 ms`** / **`16.23 ms`** / **`739.3 tok/s`** | **步时 -9.0% / 吞吐 +7.7%** |
| **128K90 C=16（Opt 达标上限）** | 步时 / 稳态 TPOT / 满批吞吐 | `68.65 ms` / `20.96 ms` *(超限)* / `763.4 tok/s` | **`62.49 ms`** / **`18.66 ms` *(达标)*** / **`857.3 tok/s`** | **同并发 +12.3%；SLA 达标容量 `686.7 → 857.3 tok/s` (`+24.8%`!)** |
| **128K90 C=24** | 步时 / 稳态 TPOT / 满批吞吐 | `90.01 ms` / `26.04 ms` / `921.5 tok/s` | **`82.91 ms`** / **`23.54 ms`** / **`1019.3 tok/s`** | **步时 -7.9% / 吞吐 +10.6%** |
| **`2K/200 C=32`** | TTFT P99 / TPOT P99 (P50) / 输出吞吐 | `6871.3 ms` / `43.77 (20.99) ms` / `541.5 tok/s` | **`6470.7 ms`** / **`42.65 (19.51) ms`** / **`592.6 tok/s`** | **TTFT P99 -5.8% / TPOT P99 -2.6% (P50 -7.1%) / 吞吐 +9.4%** |

---

### 3.2 全层级精度与业务回归结果（Final `63c8738fc`）

- **L1 算子精度**：3 个自研 AscendC 算子 34/34 形状、>5 亿元素全部 `mis=0, s_max=0.00e+00`（[l1_0ulp_results.txt](file:///mnt/share_space/zhangshuai/my-complex-task/qwen/qwen27/custom_ops_v2/l1_0ulp_results.txt)）。
- **L2/L3 严格贪心逐 token 校验**：4-die 与 2-die 在 `mbt=32768` 下均通过 **5/5 短提示（32/32）+ 3/3 长上下文（8K/16K/128K90 16/16）100% 逐 token 零误差**。
- **L4 GPQA Diamond 业务精度回归**（4-die，198 题 × 4 种子 = 792 配对，`max_tokens=131072`，`concurrency=96`，Model Card Thinking Mode 推荐采样参数 `T=1.0, top_p=0.95, top_k=20, reasoning_effort=xhigh`）：

| 版本 | 正确题数 / 总对数 | 准确率 | 错误 / 解析失败 / 截断 | 总输出 Token | 端到端耗时 | 端到端吞吐 |
|---|---:|---:|---:|---:|---:|---:|
| Stock (`4ec488863`) | `713 / 792` | `90.03%` | `0 / 6 / 2` | `11,853,751` | `6248.0 s` | `1897.2 tok/s` |
| **Final (`63c8738fc`)** | **`715 / 792`** | **`90.28%` (`+0.25 pp`)** | **`0 / 3 / 2`** | `11,889,003` | **`5661.5 s` (`-586.5 s`)** | **`2100.0 tok/s` (`+10.7%`)** |

> 集群自助法 95% 置信区间：`[-1.52 pp, +2.02 pp]`，精度无任何退化且实测端到端推理速度提升 **+10.7%**。详情见 [baseline_4die_summary.json](file:///mnt/share_space/zhangshuai/my-complex-task/qwen/qwen27/gpqa_diamond/baseline_4die/baseline_4die_summary.json) 与 [candidate_4die_v2_summary.json](file:///mnt/share_space/zhangshuai/my-complex-task/qwen/qwen27/gpqa_diamond/candidate_4die_v2/candidate_4die_v2_summary.json)。

---

### 3.3 PD 分离（`2K/200`）当前已完成结果（2P2D 寻优与优化版 3-repeat）

脚本：[run_pd_bench.py](file:///mnt/share_space/zhangshuai/my-complex-task/qwen/qwen27/pd_2k200/run_pd_bench.py)（`MooncakeConnectorV2`, `use_ascend_direct=True`，混合 GDN + INT8-KV 下验证外部 KV 命中率 `100.0%`，`errors=0`）。

- **2P2D（2die P `8,9` + 2die D `10,11`）8 组参数寻优结论**：
  - `2K/200` 在 2P2D 下显著偏 **Prefill-bound**（Decode 侧仅需处理 15～20 并发，TPOT P99 稳定在 `<16 ms`）。
  - `pmbt=32768` 批过大导致 Decode 饥饿；`pmbt=4096` 损失 GEMM 密度；`mtp=5` 拖慢 TPOT 至 `20.1 ms`；开启 `use_layerwise=True` 可掩盖逐层 KV 推送开销。
  - **2P2D 胜出配置**：`pmbt=8192 + dmbt=2048 + max_num_seqs=128 + mtp=3 + prefill --enforce-eager + use_layerwise=True`。
- **2P2D 优化版（`63c8738fc`）3-repeat 中位数**（[2p2d/final_opt/summary.json](file:///mnt/share_space/zhangshuai/my-complex-task/qwen/qwen27/pd_2k200/2p2d/final_opt/summary.json)）：

| 拓扑 / 并发 | TTFT P50 (ms) | TTFT P99 (ms) | TPOT P99 (ms) | Output 吞吐 (tok/s) | 对比同卡数混部（4-die C=64） |
|---|---:|---:|---:|---:|---|
| 2P2D `C=32` | `3049.0` | `5518.4` | **`15.56`** | `789.8` | TPOT P99 较 2-die 混部 `42.65 ms` 降 **`-63.5%`** |
| 2P2D `C=64` | `5728.3` | `10829.8` | **`15.23`** | `962.8` | TPOT P99 较 4-die 混部 `46.74 ms` 降 **`-67.4%`**（TTFT P99 代价 `7.7s → 10.8s`） |
| 2P2D `C=96` | `8483.1` | `16208.6` | **`15.16`** | **`1029.0`** | 高并发下 TPOT 依然锁死在 `15.2 ms` 以内 |

---

## 四、已评估并证伪/主动放弃的路线（防踩坑备忘）

1. **2-pass Cascade QFA INT8**：12K 后缀固定开销下界达 `717 μs`，拆为两趟（`705+717=1422 μs`）反慢于单趟（`1088 μs`）。
2. **Triton `GDN RecoverSSM`（`--use-replayssm`）**：单测 `221 μs` 显著慢于原生 `fla_npu.recurrent_gated_delta_rule`（`147 μs`，已达 HBM 带宽 81%）。
3. **CANN `npu_mm_all_reduce_base` W8A8**：CANN 9.3.0.P253 报错 `ascend910_93` 未注册 `MatmulAllReduce_72`。
4. **`TP=4` 融合 `npu_mm_reduce_scatter_base`**：4 卡环形归约顺序与确定性 AllReduce 存在 1 BF16 ULP 偏差；已改用位等价 `QBM+ReduceScatter`。
5. **非源码对齐的 Triton 融合动态量化**：因 `vrec` / 舍入边界差 1-ULP 在 Wave 1 主动回退，已在 Wave 2 通过 3 个源码级 0-ULP AscendC 算子彻底替代并实现更大收益。

---

## 五、当前阻塞与解锁后收尾计划

- **当前阻塞**：`2026-12-24 10:41–10:45 UTC` 起，宿主机全部 16 die 均被外部容器 `VLLM::Worker_TP` 占满（NPU 0～3 为外部 Host PID `2165559..2165730`；NPU 4～7 为外部 Host PID `2461240..2461248`，每 die `56.7 GB`），4P4D 寻优启动时显存不足退出。本容器内无残留 NPU 进程，代码库干净处于 `63c8738fc`。
- **NPU 4～7（die `8..15`）释放后的 3 步收尾计划**：
  1. 执行 **4P4D 5 组参数寻优**（`pmbt=8192/16384/32768`, `mtp=3/4`, `layerwise vs pull`, `C=64, 128, 192`）并选出胜出配置；
  2. 运行 **4P4D 优化版 3-repeat 正式测试**（`4p4d/final_opt`）；
  3. 临时切回 Stock `4ec488863`，按完全相同的寻优参数跑完 **`2p2d/final_stock` 与 `4p4d/final_stock`（各 3-repeat）**，恢复 `opt/qwen38-27b-w8a8c8` (`63c8738fc`) 后输出最终 PD 优化前后对比报告。

### 补丁重放与一键回滚命令
```bash
# 按 5 个逻辑 Commit 重放（保留 zhangshuai404 <451894026@qq.com> 提交历史）
cd /vllm-workspace/vllm-ascend
git checkout 4ec488863837a0b4562a6217c302c3fa96652d9f
git am /mnt/share_space/zhangshuai/my-complex-task/qwen/qwen27/patches_v2/000*.patch

# 或单文件统一补丁重放 / 回滚
git apply /mnt/share_space/zhangshuai/my-complex-task/qwen/qwen27/patches_v2/all_changes_unified.patch
git apply -R /mnt/share_space/zhangshuai/my-complex-task/qwen/qwen27/patches_v2/all_changes_unified.patch
```
