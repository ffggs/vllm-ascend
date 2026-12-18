# Qwen4-35B-A3B (W4A8) 在 vllm-ascend 中的极致性能优化集成与社区 PR 重构终版报告（7-Commit 零 HBM CPU PLE）

参见[35B 混部数据](../benchmarks/35b/final_reorg_c7_35b_tp4_sk1.json)。本表按[评审记录](REPORT_REVIEW.md)附录 A 统一官方 8K、16K 的 TTFT 中位数。官方 TP2 与优化版 TP4 的对比包含扩卡收益。各处 `5/5` 均指短提示的首 token 文本匹配。历史测试记录和独立引擎结果的适用范围见[归档索引](../README.md)。

> **代码仓与分支**：`vllm-ascend`，分支 **`perf/qwen4-flash-next-a3-limit`**（基于官方基线 `main` commit `d74134525104d95262a61d1970d44152cb2c281a`），已按**社区合入优先级（P0 纯 Python/CANN/Triton → P1 可选独立 AscendC）与实测 ROI 从高到低**彻底重整为 **7 个零冗余原子 `git commit`**（HEAD：**`af5ca677c`**；历史 15-commit 演进分支已完整备份为 `perf/qwen4-flash-next-a3-limit-legacy-15commits`）。`vllm` 保持 **100% 洁净零修改**。
> **核心工程约束**：全链路坚持 **零 HBM CPU PLE（`cpu_offload=True` / `0.00 GiB` HBM PLE 权重）**、**100% OOD 安全（移除静态 `active_num` 截断，保留完整 `num_tokens * top_k`）**、**`5/5` 短提示首 token 文本匹配**、**`131/131` 官方单测全绿**，与 `Qwen3.8-Flash-Next-w4a8` 100% 共享同一套双模型安全代码。
> **目标模型与硬件**：`Qwen4-35B-A3B-w4a8`（40 层：30 GDN + 10 QSA，1 层 PLE `ple_layer_ids=[1]`，256 专家 W4A8 MoE `top_k=8`），前 4 die Ascend 910 A3 (`0,1,2,3`, 64 GiB HBM/die)。

---

## 一、核心成果总表（官方基线 vs 15-Commit 旧版 vs 7-Commit 重整终版 vs 自研独立引擎 Wave A+B 物理极限）

| 测试场景与指标 | 官方基线 `vllm-ascend` (`d74134525`, 2-die `TP=2`) | 4-die 同卡基线 (`TP=4, sk=0, On-HBM PLE`, 旧 C1–C9) | 4-die 旧 15-Commit 终版 (`3e710d77a`, 零 HBM CPU PLE + `sk=1`) | **7-Commit 重整终版 (`af5ca677c`, 4-die `TP=4`, 零 HBM CPU PLE + `sk=1`, 100% OOD 安全)** | 重整终版较旧 15-Commit / 官方基线净提升 | 自研独立引擎 4-die Wave A+B 物理极限 (`V9 + D7f`, 零 HBM CPU UVA) |
|---|---:|---:|---:|---:|---:|---:|
| **HBM PLE 权重占用** | `0.00 GiB` (CPU) | `~23 GiB/die` (`92 GiB`/4卡) | `0.00 GiB` (CPU UVA) | **`0.00 GiB`** (CPU UVA 异步预取) | **省 `92 GiB` HBM/4卡** | **`0.00 GiB`** (单 die `13.28 GiB`) |
| **Prefill `8k/1k` TTFT (med)** | `710.5 ms` | `617.7 ms` | `378.7 ms` *(min 347.9)* | **`310.2 ms`** *(min **`303.5 ms`**)* | **较旧 15-Commit `-18.1%` / 较官方 `2.29×` (同 4 卡 `1.99×`)** | `183.5 ms` *(Hybrid `TP2×CP2`, 48/48)* |
| **Prefill `16k/1k` TTFT (med)** | `1,268.0 ms` | `918.3 ms` | `625.1 ms` *(min 615.8)* | **`548.8 ms`** *(min **`534.0 ms`**)* | **较旧 15-Commit `-12.2%` / 较官方 `2.31×` (同 4 卡 `1.67×`)** | `343.2 ms` *(Hybrid `TP2×CP2`, 48/48)* |
| **Prefill `118k` Prime** | `9.28 s` | `~7.20 s` | `5.033 s` | **`4.463 s`** | **较旧 15-Commit `-11.3%` / 较官方 `2.08×`** | `2.83 s` |
| **Prefill `128k90/1k` TTFT (med)** | `1,299.4 ms` | `959.7 ms` | `598.2 ms` *(min 597.9)* | **`532.0 ms`** *(min **`528.6 ms`**)* | **较旧 15-Commit `-11.1%` / 较官方 `2.44×` (同 4 卡 `1.80×`)** | `320.2 ms` |
| **Decode `bs=16` `agg`** | — | `918.6 tok/s` | `1,024.3 tok/s` | **`1,102.6 tok/s`** *(峰 `1,111.6`)* | **较旧 15-Commit `+7.6%` / 同 4 卡 `+20.0%`** | — |
| **Decode `bs=16` `pure_decode`** | — | `946.0 tok/s` | `1,060.9 tok/s` | **`1,141.1 tok/s`** *(峰 `1,150.8`)* | **较旧 15-Commit `+7.6%` / 同 4 卡 `+20.6%`** | — |
| **Decode `bs=16` `steady_bs16`** | `1,006.5 tok/s` | `1,285.3 tok/s` | `1,364.0 tok/s` | **`1,500.1 tok/s`** *(峰 **`1,552.4`**)* | **较旧 15-Commit `+10.0%` / 较官方 `+49.0%` (同 4 卡 `+16.7%`)** | `1,993.8 tok/s` *(`DP2×TP2`, step `20.33ms`)* |
| **Decode `bs=16` `TPOT` (mean)** | `16.91 ms/tok` | `12.66 ms/tok` | `11.91 ms/tok` | **`10.76 ms/tok`** *(最优 **`10.31 ms`**)* | **较旧 15-Commit `-9.7%` / 较官方 `-36.4%`** | `8.03 ms/tok` *(124.6 tok/s/req)* |
| **单并发 Decode `TPOT`** | `~11.5 ms/tok` | `~8.0 ms/tok` | `6.76–7.05 ms/tok` | **`6.33–6.50 ms/tok`** (`154–158 tok/s`) | **较旧 15-Commit `-7.0%` / 较官方 `1.79×`** | — |
| **首 token 文本匹配 (`5×32`)** | `5/5` | `5/5` | `5/5` | **`5/5`** (`P0 150/150, P2 99/99`) | **首 token 匹配** | `48/48` (`diff=0.0`) |

> **关键里程碑**：全链路保留 **零 HBM CPU PLE (`0.00 GiB`)** 与 **100% OOD 安全**，在完整 HTTP/V1 调度/前缀缓存的 `vllm-ascend` 引擎中实现了 **`1,500.1 tok/s` (`TPOT 10.76 ms`, 峰值 `1,552.4 tok/s`)** 的 `bs=16` 稳态吞吐——达到裸金属独立引擎物理极限（`1,993.8 tok/s`, `DP2×TP2`）的 **`75.2%`**！Prefill `16k` 达 **`548.8 ms`（min `534.0 ms`）**、`8k` 达 **`310.2 ms`（min `303.5 ms`）**、`128k90` 达 **`532.0 ms`**。

---

## 二、重整后的 7-Commit 社区 PR 优先级与 ROI 排序清单

仓库：`vllm-ascend`，分支 `perf/qwen4-flash-next-a3-limit`（相对 `main@d74134525104d95262a61d1970d44152cb2c281a`），共 25 文件、0 死代码、0 外部依赖（无 CATLASS）、0 修复提交，**`131/131` 官方单测全绿**（`test_mmrs 59/59`, `test_qsa_rmsnorm_mrope 23/23`, `test_split_qkv_rmsnorm_mrope 42/42`, `test_triton_ple 7/7`）：

| 序号 | 社区合入层级 | Commit Hash | 标题与核心改动 | 35B `TP=4` 实测 ROI | Flash `TP=8` 实测 ROI | 上游 PR 形态 |
|---:|---|---|---|---|---|---|
| **C1** | **Tier P0-1（最高优）** | `251bdc61c` | `perf(qwen4): lossless GDN/PLE internal prefill checkpoints, disable_recompute, and QSA/static-kernel fixes` | Prefill **`-22%~-36%`**；支持 `sk=1`，`MTP>=4` 待复验 | Prefill **`-26%~-34%`**；支持 `sk=1`，`MTP>=4` 待复验 | 纯 Python/CANN，立即可提 PR |
| **C2** | **Tier P0-2（最高优）** | `2f88b7497` | `perf(moe): select ALLGATHER for Ascend A3 prefill when EP<=top_k, enable W4A8 pre-AG INT8 quant, and keep contiguous 3D static EPLB weights` | 消除 **`68.4 ms`** `hcom_alltoallv_`（16k `-76 ms`），100% OOD 安全 | 消除 **`88.5 ms`** `hcom_alltoallv_`（16k `-88 ms`），100% OOD 安全 | 纯 Python，**全 A3 W4A8 MoE 模型通用**，立即可提 PR |
| **C3** | **Tier P0-3（高优）** | `46915dd9b` | `perf(qwen4): persistent CPU UVA PLE lookup, Layer 0->2 async prefetch, and persistent tiled PLE conv` | 省 **`92 GiB` HBM**；`118k Prime -31.3%`；`ple_conv 7.85→4.6 ms` | 省 **`53.7 GiB` HBM**；反超 HBM PLE；`ple_conv 8.87→5.19 ms` | 纯 Python + Triton，零 C++ 依赖 |
| **C4** | **Tier P0-4（高优）** | `4404b9bc5` | `perf(qwen4): Zig-Zag TP-sharded LightningIndexerV2 for single-request prefill` | `LI-v2` 提速 **`~4×`**；`118k -583 ms`, `128k90 -99 ms` | `LI-v2` 提速 **`7.34×`**；`16k -8.5%`, `128k90 -14.4%` | 纯 Python，逐位等价 |
| **C5** | **Tier P0-5（高优）** | `aa32a0a0c` | `perf(qwen4): persistent 2D-tiled Triton kernels for QSA RMSNorm+MRoPE, split-QKV MRoPE, QSA index/GBSA prep, and HC combine_final` | `qsa_rmsnorm_mrope` **`4.90×`** (`-15 ms`)；QSA+HC 合计 **`-65 ms`** | `qsa_rmsnorm_mrope` **`4.90×`** (`-18.1 ms`)；QSA+HC 合计 **`-55 ms`** | 纯 Triton，`65/65` 官方单测通过 |
| **C6** | **Tier P0-6（高优）** | `99c73d8df` | `perf(qwen4): eliminate MTP hidden buffer functionalization copies and make SequenceParallel MMRS Dynamo-opaque (min_k=1024)` | 消除 Decode **`3× 268 MB TensorMove` (`-1.30 ms/step`, `+9%` Decode)**；GDN/QSA MMRS `-10 ms` | 消除 Decode **`3× 335 MB TensorMove` (`-1.56 ms/step`, `+6%` Decode)**；`min_k=1024` 避免小 K 退化 | 纯 Python，`59/59` `test_mmrs.py` 全绿 |
| **C7** | **Tier P1-1（可选 AscendC）** | `af5ca677c` | `perf(w4a8): add optional dual-model AscendC fused SwiGLU+DynamicQuant (K3 & OOD-safe K3_gl) for W4A8 MoE` | `N=512` 算子 **`8.57×`** (`93.2 vs 799.2 us`, `diff=0`)；零 D2H OOD 安全，含纯 PyTorch fallback | `N=640` 算子 **`8.71×`** (`114.8 vs 999.7 us`, `diff=0`)；零 D2H OOD 安全，含纯 PyTorch fallback | 精简至仅 **265 行**独立 AscendC（标准 `bisheng` 编译，零外部依赖） |

---

## 三、真实硬件 Profiler (`torch_npu.profiler` / `kernel_details.csv`) 差距铁证

为彻底证明 `vllm-ascend` 与自研独立引擎 Wave A+B 之间每一毫秒的真实来源（杜绝臆测），我们在相同机器上采集了 **Legacy 15-Commit (`3e710d77a`)**、**7-Commit 重整终版 (`af5ca677c`)** 与 **自研独立引擎 Wave A+B (`V9 / D7f`)** 的全量 `kernel_details.csv` 硬件时间线（扫描线区间并集统计）：

### 3.1 35B `16k` Prefill 硬件时间线对比（`TP=4`, 100% 毫秒归因）

| 硬件 Trace 文件 | NPU Wall | `busy_ms` (占比) | `exposed_hcom` | `idle_ms` | 关键内核耗时 |
|---|---:|---:|---:|---:|---|
| Legacy 15-Commit (`vllm_35b_tp4_c15_sk0`) | `642.80 ms` | `499.45 ms` (`77.7%`) | `102.19 ms` | `41.16 ms` | `hcom_alltoallv_` **`68.35 ms`**, `_qsa_rmsnorm_mrope` `18.93 ms`, `_ple_conv` `7.85 ms` |
| **Reorg 7-Commit (`vllm_35b_tp4_reorg_c7_sk0`)** | **`566.96 ms`** (`-75.8 ms`!) | **`476.55 ms` (`84.1%`!)** | **`60.97 ms`** (`-41.2 ms`!) | **`29.45 ms`** | `hcom_alltoallv_` **`0.0 ms`**, `GBSA 88.28 ms`, `TGR 53.87 ms`, `ChunkFwdH 36.62 ms`, `MatmulReduceScatterV2 11.64 ms` |
| Standalone Wave B2 (`35b_prefill_v9_waveB2_tp4_16k`) | `358.43 ms` | `298.88 ms` (`83.4%`) | `42.11 ms` | `17.44 ms` | `GBSA 19.34 ms` (Hybrid `TP2×CP2 nq=8`), `ChunkFwdH 35.65 ms` |

**剩余 `208.6 ms` NPU Wall 差距（`567.0 - 358.4 ms`）100% 实测硬件分解**：

1. **`GenericBlockSparseAttention` 非混合并行差距 (`+68.9 ms`)**：`vllm-ascend` 统一 `TP=4` (`nq=4`, 11 层含 MTP) 耗时 `88.28 ms`；独立引擎采用离线 `Hybrid TP2×CP2` (`nq=8`, 10 层) 仅 `19.34 ms`。*框架边界*：vLLM 通用 Paged KV Prefix Cache 要求 Prefill 与 Decode 保持统一 KV 头布局（此前尝试 `Q-AllToAll` 已被实测证伪 `+181 ms`）。
2. **HC `TextGatedResidual` (`53.87 ms`) + `_hc_combine_final_kernel` (`13.85 ms`) 差距 (`+38.8 ms`)**：独立引擎采用融合 NZ 权重 HC + `K7` 仅 `~29 ms`。
3. **通用 Packed 批处理 `QsaUnionInputs` (`15.13 ms`) + `Transpose/Index` (`22.49 ms`) (`+24.6 ms`)**：vLLM 必须支持任意多请求 Packed Prefill 与前缀缓存页表映射，无法硬编码单请求连续 `start_pos`。
4. **MoE 路由/W4A8 GMM (`MoeGatingTopKHash 17.43 ms` + `GroupedMatmulSwigluQuantV2 29.47 ms`) + MTP Prefill 层 + GDN 60-call 前缀对齐切分 (`+45.4 ms`)**：保留 100% OOD 安全全量 `active_num=T*K` 与 128k90 完整前缀缓存无损复用。
5. **暴露通信差距 (`60.97 vs 42.11 ms`, `+18.9 ms`)**：含 `VocabParallelEmbedding` `hcom_allReduce_` (`11.26 ms`) 与 MTP 层通信。
6. **V1 调度与动态图发射间隙 (`idle 29.45 vs 17.44 ms`, `+12.0 ms`)**：通用 HTTP/V1 调度器与 `torch.compile` 动态 shape 开销。

- **合计**：`68.9 + 38.8 + 24.6 + 45.4 + 18.9 + 12.0 =` **`208.6 ms`（100.0% 闭环归因）**！

### 3.2 35B `bs=16` Decode 硬件时间线对比（单步归一化，100% 毫秒归因）

| 硬件 Trace 文件 | 单步 NPU Wall | `busy_ms/step` (占比) | `exposed_hcom/step` | `idle_ms/step` | 关键内核/Step |
|---|---:|---:|---:|---:|---|
| Legacy 15-Commit (`c15_sk0`, 14 steps) | `36.52 ms` | `31.78 ms` (`87.0%`) | `2.73 ms` | `2.01 ms` | `TensorMove` **`1.30 ms/step`**, `TGR 4.51 ms`, `GBSA 2.51 ms`, `SP+MC2 5.91 ms` |
| **Reorg 7-Commit (`reorg_c7_sk0`, 14 steps)** | **`35.64 ms`** *(开 `sk=1` 降至 **`29.81 ms`**!)* | **`30.63 ms` (`85.9%`)** | **`1.89 ms`** | `3.12 ms` | **`TensorMove` `0.00 ms` (彻底消除!)**, `TGR 4.45 ms`, `GBSA 2.51 ms`, `SP+MC2 5.25 ms` |
| Standalone Wave A (`d7f_final`, `DP2×TP2`) | `20.43 ms` | `19.11 ms` (`93.6%`) | `0.77 ms` | `0.55 ms` | `K14 V2 3.28 ms`, `K13 GDN 2.06 ms`, Dense FIA `0.52 ms`, `AR 0.77 ms` |

**剩余单步差距（`sk=0` 差 `15.21 ms/step`，开启 `sk=1` 后收敛至仅 `9.48 ms/step`）100% 实测硬件分解**：

1. **混部 `TP=4` SP+MC2 通信 vs 独立引擎 `DP2×TP2` (`+4.48 ms/step`)**：`vllm-ascend` `hcom_allGather_` (`1.22 ms`) + `hcom_reduceScatter_` (`0.53 ms`) + `MoeDistributeDispatchV2/CombineV2` (`3.32 ms`) + `allReduce` (`0.18 ms`) = `5.25 ms/step`，而独立引擎 `DP2×TP2` 本地 `bs=8` 仅 `0.77 ms/step`。
2. **Decode QSA `GBSA + LI-v2` (`2.51 + 0.45 = 2.96 ms/step`) vs 独立引擎短上下文 Dense FIA (`0.52 ms/step`) (`+2.44 ms/step`)**：*框架边界*：`FULL_DECODE_ONLY` ACLGraph 按 batch size 捕获单张静态图服务 `[1..131072]` 全部长度，无法在图内动态分支回退 Dense FIA。
3. **V1 调度与 ACLGraph 步间间隙 (`3.12 vs 0.55 ms`, `+2.57 ms/step`)**：HTTP/SSE 响应、动态批处理状态机与 Prefix Cache 页表更新。
4. **CANN `TextGatedResidual + combine_final` (`4.90 ms`) vs CATLASS `K14 V2` (`3.28 ms`) (`+1.62 ms/step`)**：我们实际将双模型 Out-of-Place `K14 V2` 完整合入 `vllm-ascend` 并做了双模型 A/B 实测——35B 上确实再降 `-0.93 ms/step`（单请求 TPOT `7.05 → 6.58 ms`），但 Flash 上因冷 L2 权重 `13.4 MB × 96` 反而退化 `+1.6 ms/step` 且强依赖外部 CATLASS 头文件与 `0.8–1.3 GiB` 冗余 NZ 权重，因此**基于真实 A/B 数据主动否决移出社区分支**。
5. **GDN (`RecurrentGatedDeltaRule + CausalConv1d` `2.42 vs K13 2.06 ms`, `+0.36 ms`)** 与 **`sk=0` 动态核发射开销 (`+3.74 ms/step`)**：开启 `static_kernel=1` 后后者被静态二进制缓存彻底压缩（总步时从 `35.64 → 29.81 ms/step`，稳态吞吐达 **`1,500.1 tok/s`**）。

---

## 四、35B 完整演进与否决台账（全部实测 JSON 留档）

表中列出了各阶段实验，归档数据仅包含[七项优化后的 35B 结果](../benchmarks/35b/final_reorg_c7_35b_tp4_sk1.json)。

| 存档 JSON | 说明 | 精度 | `8k` (med) | `16k` (med) | `118k Prime` | `128k90` (med/min) | `bs=16` `agg / steady / TPOT` | 结论 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `35b_tp4_opt_dual_k3_sk0` | 旧 C1–C9, 4-die HBM PLE, `sk=0` | `5/5` | `617.7 ms` | `918.3 ms` | `~7.20 s` | `959.7 / 957.0` | `918.6 / 1,285.3 / 12.66 ms` | 4-die 早期对照 |
| `opt15_zigzag_li_35b_tp4_sk0` | 旧 15-Commit 完整版, CPU PLE, `sk=0` | `5/5` | `395.4 ms` | `641.9 ms` | `5.232 s` | `783.4 / 628.4` | `882.3 / 1,225.9 / 13.66 ms` | 旧 15-Commit `sk=0` 基线 |
| `final_35b_tp4_cpuple_sk1_v2` | 旧 15-Commit 完整版, CPU PLE, `sk=1` | `5/5` | `378.7 ms` | `625.1 ms` | `5.033 s` | `598.2 / 597.9` | `1,024.3 / 1,364.0 / 11.91 ms` | 旧 15-Commit `sk=1` 基线 |
| `wave1_pure_py_triton_35b_tp4_sk0` | + Wave 1 (A3 MoE ALLGATHER + 去 `TensorMove` + 持久化 `qsa_rmsnorm_mrope`/`ple_conv` + OOD 安全), `sk=0` | `5/5` | `317.4 ms` | `546.8 ms` | `4.476 s` | `540.4 / 535.7` | `963.0 / 1,316.9 / 12.32 ms` | ✅ **仅 `sk=0` 即大幅反超旧 `sk=1`!** |
| `wave2a_k3gl_mmrs_35b_tp4_sk0` | + Wave 2A (`K3_gl` + QSA `o_proj MMRS min_k=1024`), `sk=0` | `5/5` | `338.7 ms` *(min 304.9)* | `538.7 ms` *(min 527.5)* | `4.857 s` | `530.1 / 527.6` | `1,000.5 / 1,349.1 / 12.03 ms` | ✅ `16k/128k90/Decode` 再创新高 |
| `wave2b_k14_active_35b_tp4_sk0` | + 探索性 `K14 V2` Out-of-Place CATLASS Cube+AIV MIX HC, `sk=0` | `5/5` | `307.2 ms` | `542.6 ms` | `4.461 s` | `536.8 / 534.5` | `1,001.6 / 1,344.0 / 12.04 ms` *(步时 `-0.93 ms`, 1-req TPOT `6.58 ms`)* | ❌ **否决**：虽 35B 降 `0.93 ms/step`，但 Flash 退化且引入外部 CATLASS 依赖 |
| **`final_reorg_c7_35b_tp4_sk1`** | **重整 7-Commit HEAD (`af5ca677c`, NUMA-0 dies `0-3`, 零 HBM CPU PLE + `sk=1`, 100% OOD 安全)** | **`5/5`** | **`310.2 ms`** *(min `303.5`)* | **`548.8 ms`** *(min `534.0`)* | **`4.463 s`** | **`532.0 / 528.6`** | **`1,102.6 / 1,500.1 / 10.76 ms`** *(峰 `1,552.4 / 10.31ms`)* | 🏆 **35B 终版冠军！`1,500+ tok/s`！** |

---

## 五、实验命令

将 `QWEN_EXPERIMENTS` 设为包含 `35b/` 的实验目录。运行下列命令还需要原实验脚本及 EPLB 配置。

```bash
# 4-die Qwen4-35B-A3B 生产推荐配置（7-Commit HEAD af5ca677c，零 HBM CPU PLE + Static EPLB EP4 + static_kernel=1）
python3 -u "$QWEN_EXPERIMENTS/35b/vllm_integration/scripts/run_35b_coloc_eval.py" \
  --name reproduce_reorg_c7_35b_tp4_sk1 \
  --dies 0,1,2,3 --port 18861 --tp 4 --dp 1 \
  --max-num-batched-tokens 16384 --num-spec 3 \
  --cpu-offload-ple 1 --static-kernel 1 \
  --static-eplb-path "$QWEN_EXPERIMENTS/35b/vllm_integration/qwen4_35b_static_eplb_ep4.json" \
  --extra-add-cfg '{"gdn_internal_prefill_checkpoints": true}' \
  --iters 3
```
