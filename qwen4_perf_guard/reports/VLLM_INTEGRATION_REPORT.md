# Qwen3.8-Flash-Next & Qwen4-35B-A3B 在 vllm-ascend 中的极致性能优化与社区 PR 重构终版报告（7-Commit 零 HBM CPU PLE）

参见[Flash-Next 混部数据](../benchmarks/flash/final_reorg_c7_flash_tp8_sk1.json)和 [PD 并发数据](../benchmarks/flash_pd/pd_concurrency_tpot20.json)。本表按[评审记录](REPORT_REVIEW.md)附录 B 统一 Flash-Next 的稳态吞吐口径。官方基线的 `steady_state_bs16_tok_s_mean` 为 1,231.9 token/s。各处 `5/5` 均指短提示的首 token 文本匹配。历史测试记录和独立引擎结果的适用范围见[归档索引](../README.md)。

> **代码仓与分支**：`vllm-ascend`，分支 **`perf/qwen4-flash-next-a3-limit`**（基于官方基线 `main` commit `d74134525104d95262a61d1970d44152cb2c281a`），已综合独立引擎 Wave A+B 全部优化与实测硬件 Profiler 证据，按**社区合入优先级（Tier P0 纯 Python/CANN/Triton → Tier P1 可选独立 AscendC）与实测 ROI 从高到低**彻底重整为 **7 个零冗余原子 `git commit`**（HEAD：**`af5ca677c`**；旧 15-commit 演进分支完整备份为 `perf/qwen4-flash-next-a3-limit-legacy-15commits`）。`vllm` 保持 **100% 洁净零修改**。
> **核心工程原则**：
>
> 1. **全链路保留零 HBM CPU PLE（`cpu_offload=True` / `0.00 GiB` HBM PLE 权重）**，节省 `53.7–92 GiB` 宝贵 HBM 留给长上下文 KV Cache，且性能全面反超 On-HBM PLE；
> 2. **100% OOD 安全**：彻底移除早期静态 `active_num` 截断 (`cap_mult`)，保留完整 `active_num = num_tokens * top_k`；
> 3. **双模型通用 + 社区安全**：全部 7 个 Commit 同时在 `Qwen3.8-Flash-Next-w4a8`（48 层, 512 专家 `top_k=10`）与 `Qwen4-35B-A3B-w4a8`（40 层, 256 专家 `top_k=8`）上闭环实测通过 **`5/5` 短提示首 token 文本匹配**，**`131/131` 官方单测全绿**，零外部依赖（无 CATLASS），对非 Qwen4 模型零副作用；
> 4. **真实硬件 Profiler 铁证**：所有与自研独立引擎 Wave A+B 的剩余差距均基于同机 `torch_npu.profiler` (`kernel_details.csv` 扫描线区间并集) 逐毫秒 100% 闭环归因。

---

## 一、双模型核心结果总览（官方基线 vs 旧 15-Commit vs 7-Commit 重整终版 vs 独立引擎 Wave A+B 物理极限）

### 1.1 Qwen3.8-Flash-Next 8 卡混部（Colocated, `TP=8, EP=8, MTP=3, enable_static_kernel=True`, 零 HBM CPU PLE）

| 测试场景与指标 | 官方基线 (`d74134525`, 4k, CPU PLE) | 旧 15-Commit 终版 (`3e710d77a`, 零 HBM CPU PLE + `sk=1`) | **7-Commit 重整终版 (`cb2d78b46`¹, 零 HBM CPU PLE + `sk=1`, 100% OOD 安全)** | 重整终版较旧 15-Commit / 官方基线提升 | 自研独立引擎 Wave A+B 物理极限 (`V14 + D14`, 零 HBM CPU UVA, MTP=5) |
|---|---:|---:|---:|---:|---:|
| **HBM PLE 权重占用** | `0.00 GiB` | `0.00 GiB` | **`0.00 GiB`** (CPU UVA 异步预取) | **省 `53.7–107 GiB` HBM** | **`0.00 GiB`** |
| **Prefill `8k/1k` TTFT (med)** | `1,000.2 ms` | `421.4 ms` *(min 404.7)* | **`355.6 ms`** *(min **`355.6 ms`**)* | **较旧版 `-15.6%` / 较官方 `2.81×` (`-64.4%`)** | `195.5 ms` *(Hybrid `TP2×CP4`, 48/48)* |
| **Prefill `16k/1k` TTFT (med)** | `1,705.6 ms` | `679.9 ms` *(min 664.4)* | **`623.0 ms`** *(min **`606.5 ms`**)* | **较旧版 `-8.4%` / 较官方 `2.74×` (`-63.5%`)** | `341.2 ms` *(Hybrid `TP2×CP4`, 48/48)* |
| **Prefill `118k` Prime** | `11.84 s` | `5.516 s` | **`5.093 s`** | **较旧版 `-7.7%` / 较官方 `2.32×`** | `2.75 s` |
| **Prefill `128k90/1k` TTFT (med)** | `1,681.6 ms` | `707.7 ms` | **`674.6 ms`** *(min **`659.0 ms`**)* | **较旧版 `-4.7%` / 较官方 `2.49×`** | `304.4 ms` |
| **Decode `bs=16` `agg`** | `797.4 tok/s` | `978.6 tok/s` | **`1,036.8 tok/s`** *(峰 `1,044.0`)* | **较旧版 `+5.9%` / 较官方 `+30.0%`** | — |
| **Decode `bs=16` `pure_decode`** | `854.7 tok/s` | `1,024.9 tok/s` | **`1,081.9 tok/s`** *(峰 `1,089.1`)* | **较旧版 `+5.6%` / 较官方 `+26.6%`** | — |
| **Decode `bs=16` `steady_bs16`** | `1,231.9 tok/s` | `1,222.1 tok/s` | **`1,307.3 tok/s`** *(峰 **`1,316.9`**)* | **较旧版 `+7.0%` / 较官方 `+6.1%`** | `1,832.2 tok/s` *(`DP2×TP4`, MTP=5, step `28.30ms`)* |
| **Decode `bs=16` `TPOT` (mean)** | `14.78 ms/tok` | `13.24 ms/tok` | **`12.30 ms/tok`** *(最优 **`12.16 ms`**)* | **较旧版 `-0.94 ms (-7.1%)` / 较官方 `-16.8%`** | `8.74 ms/tok` *(114.5 tok/s/req)* |
| **首 token 文本匹配 (`5×32`)** | `5/5` | `5/5` | **`5/5`** (`P0 146/146, P4 167/167`) | **首 token 匹配** | `48/48` (`diff=0.0`) |

> ¹ 注：`final_reorg_c7_flash_tp8_sk1.json` 实跑 commit 为重整栈的 `cb2d78b46`；最终 HEAD `af5ca677c` 相对 `cb2d78b46` 仅在 `ops/mmrs.py:162` 补了 1 行 CPU 单测保护 `and input_.device.type == "npu"`（NPU 执行路径 100% 逐字等价，用于让 `test_mmrs.py` CPU 侧 59/59 全绿；35B `sk=1`、16 卡 PD 与双模型硬件 Trace 均在 `af5ca677c` 上实跑完成）。

### 1.2 Qwen3.8-Flash-Next 16 卡 PD 分离（`4×2P` + `8D TP2×DP4` + Mooncake Proxy，全 16 卡零 HBM CPU PLE）

| 场景与指标 | 官方基线 PD (`d74134525`, `8P TP2×PP4 + 8D`) | 旧 15-Commit PD (`3e710d77a`, `4×2P + 8D`) | **7-Commit 重整 PD (`af5ca677c`, `4×2P + 8D`, 全零 HBM CPU PLE)** | 重整 PD 较旧 15-Commit / 官方基线提升 | 自研独立引擎 16 卡 PD 极限 (`2×4P + 8D MC2`) |
|---|---:|---:|---:|---:|---:|
| **Direct `2P` `16k/1k` TTFT** | `1,257.0 ms` (`8P` 流水) | `1,445.9 ms` (`2P`) | **`1,175.5 ms`** (`2P` 仅 2 卡!) | **较旧 `2P` `-18.7%`；2 卡反超官方 8 卡 `-81.5 ms`!** | `~550 ms` (`4P`) |
| **Direct `2P` `128k90/1k` TTFT** | `1,657.9 ms` (`8P` 流水) | `1,375.7 ms` (`2P`) | **`1,160.5 ms`** (`2P` 仅 2 卡!) | **较旧 `2P` `-15.6%`；2 卡反超官方 8 卡 `-30.0%`!** | `~470 ms` (`4P`) |
| **`2P` `118k` Prime** | `~11.84 s` | `11.38 s` | **`9.51–9.54 s`** | **较旧 `2P` `-16.3%`** | — |
| **PD `Decode bs=16` (`1024/512`)** | `agg 973.8 / TPOT 12.22 ms` | `agg 1,053.5 / steady 1,275.6 / TPOT 12.44 ms` | **`agg 1,036.7 (峰 1,091.5) / steady 1,334.1 (峰 1,373.8) / TPOT 11.93 ms (最优 11.63 ms)`** | **较官方 3 轮均值 `agg +6.5%` (峰值 `+12.1%`), `TPOT -0.29 ms`!** | — |
| **`16k/1k` `C=64` (Out=1k)** | `23,934 In / 1,496 Out` | `27,904 In / 1,744 Out` | **`30,755 In / 1,922 Out`** (`TTFT 10.5s`, `TPOT 15.08ms`) | **较旧版 `+10.2%` / 较官方 `+28.5%`** | — |
| **`16k/1k` `C=96` (Out=1k)** | `27,076 In / 1,692 Out` | `31,306 In / 1,957 Out` | **`35,201 In / 2,200 Out`** (`TTFT 15.3s`, `TPOT 16.00ms`) | **较旧版 `+12.4%` / 较官方 `+30.0%`** | — |
| **`16k/1k` `C=128` (Out=1k)** | `28,851 In / 1,803 Out` | `33,821 In / 2,114 Out` | **`37,785 In / 2,362 Out`** (`TTFT 20.1s`, `TPOT 16.54ms`) | **较旧版 `+11.7%` / 较官方 `+31.0%`** | — |
| **`16k/1k` `C=192` (Out=1k)** | `30,938 In / 1,934 Out` (`TTFT 45.5s`) | `36,592 In / 2,287 Out` (`TTFT 36.2s`) | **`42,434 In / 2,652 Out`** (`TTFT 29.8s`, `TPOT 17.50ms`, `p90 19.68ms`) | **较旧版 `+16.0%` / 较官方 `+37.2%` (超官方 `C=256` 极限 `+33.3%`!)** | `58.9k In / 3,680 Out` *(重整 PD 达独立引擎 `72.0%`!)* |
| **`128k90/1k` `C=64` (Out=1k)** | `196,421 EffIn / 1,535 Out` | `225,166 EffIn / 1,759 Out` | **`241,212 EffIn / 1,885 Out`** (`TPOT 11.69ms`) | **较旧版 `+7.1%` / 较官方 `+22.8%`** | — |
| **`128k90/1k` `C=128` (Out=1k)** | `233,329 EffIn / 1,823 Out` | `273,381 EffIn / 2,136 Out` | **`305,950 EffIn / 2,390 Out`** (`TTFT 22.6s`, `TPOT 12.16ms`) | **较旧版 `+11.9%` / 较官方 `+31.1%`** | — |
| **`128k90/1k` `C=192` (Out=1k)** | `252,864 EffIn / 1,976 Out` (`TTFT 45.4s`) | `293,524 EffIn / 2,293 Out` (`TTFT 38.0s`) | **`331,545 EffIn / 2,590 Out`** (`TTFT 32.7s`, `TPOT 13.25ms`, `p90 16.28ms`) | **较旧版 `+12.9%` / 较官方 `+31.1%`** | `548.1k EffIn / 4,282 Out` *(重整 PD 达独立引擎 `60.5%`)* |
| **`128k90_Dsat_C128_4k` (Out=4k)** | `TTFT 32.05s`, `Out 3,454`, `D_peak 6,419` | `TTFT 26.05s`, `Out 3,615`, `D_peak 6,467` | **`TTFT 22.60s`, `In 127,688`, `Out 3,990.2`, `TPOT 20.50ms`, `D_peak 6,243`** | **TTFT `-29.5%`, 端到端 `Out +15.5%` (较旧版 `+10.4%`)** | `8D bs=128: 7,003 tok/s @ 18.28ms` |
| **PD 首 token 文本匹配 (`5×32`)** | `5/5` | `5/5` | **`5/5`** (`P0 108/146, P2 64/170, P4 74/167`) | **首 token 匹配** | `48/48` |

### 1.3 Qwen4-35B-A3B 4 卡混部（`TP=4, EP=4, MTP=3, sk=1`, 零 HBM CPU PLE；详表见 [QWEN4_35B_VLLM_REPORT.md](QWEN4_35B_VLLM_REPORT.md)）

- **Prefill**：`8k = 310.2 ms` (`min 303.5 ms`, 较旧 15-Commit `-18.1%`, 较官方 `2.29×`) | `16k = 548.8 ms` (`min 534.0 ms`, `-12.2%`, 较官方 `2.31×`) | `118k Prime = 4.463 s` | `128k90 = 532.0 ms` (`min 528.6 ms`, `-11.1%`)
- **Decode `bs=16`**：**`steady_bs16 = 1,500.1 tok/s`**（峰值 **`1,552.4 tok/s`**!）, `agg = 1,102.6 tok/s`, **`TPOT = 10.76 ms`**（最优 **`10.31 ms`**!）——达到裸金属独立引擎物理极限（`1,993.8 tok/s`）的 **`75.2%`**！
- **精度**：`5/5` (`P0 150/150, P2 99/99`)，HBM PLE 占用 **`0.00 GiB`**（省 `92 GiB`/4 卡）。

---

## 二、重整后的 7-Commit 社区 PR 优先级与 ROI 排序清单

仓库 `vllm-ascend`（分支 `perf/qwen4-flash-next-a3-limit`，相对 `main@d74134525104d95262a61d1970d44152cb2c281a`），总计 **25 文件 (+2,427 / -329 行)**——相较旧 15-Commit 的 6,830 行精简 **64%**，实现 **0 修复提交、0 死代码、0 外部依赖（无 CATLASS）、`131/131` 官方单测全绿**（`test_mmrs 59/59`, `test_qsa_rmsnorm_mrope 23/23`, `test_split_qkv_rmsnorm_mrope 42/42`, `test_triton_ple 7/7`）：

| 顺序 | 社区合入层级 | Commit Hash | 标题 | 修改文件 | Flash `TP=8` & PD 实测 ROI | 35B `TP=4` 实测 ROI | 社区 PR 策略 |
|---:|---|---|---|---|---|---|---|
| **C1** | **Tier P0-1（最高优）** | `251bdc61c` | `perf(qwen4): lossless GDN/PLE internal prefill checkpoints, disable_recompute, and QSA/static-kernel fixes` | `device/device_op.py`, `ops/gdn_checkpoint.py`, `models/qwen4_exp/{ple,qsa}.py`, `compilation/static_kernel.py` | Prefill **`-26%~-34%`**；无损 128k90 前缀缓存；支持 `sk=1`，`MTP>=4` 待复验 | Prefill **`-22%~-36%`**；支持 `sk=1`，`MTP>=4` 待复验 | **P0 立即合入**（纯 Python/CANN，0 新算子） |
| **C2** | **Tier P0-2（最高优）** | `2f88b7497` | `perf(moe): select ALLGATHER for Ascend A3 prefill when EP<=top_k, enable W4A8 pre-AG INT8 quant, and keep contiguous 3D static EPLB weights` | `ascend_forward_context.py`, `ops/fused_moe/{prepare_finalize,token_dispatcher}.py`, `quantization/methods/w4a8/w4a8.py` | 彻底消除 **`88.5 ms`** `hcom_alltoallv_`（16k `-88 ms`；PD `4×2P` 吞吐 `+12~16%`!），100% OOD 安全 | 彻底消除 **`68.4 ms`** `hcom_alltoallv_`（16k `-76 ms`），100% OOD 安全 | **P0 立即合入**（**所有 A3 W4A8 MoE 模型通用受益**） |
| **C3** | **Tier P0-3（高优）** | `46915dd9b` | `perf(qwen4): persistent CPU UVA PLE lookup, Layer 0->2 async prefetch, and persistent tiled PLE conv` | `models/qwen4_exp/{ple_embedding,model}.py`, `ops/triton/qwen4_exp/ple_lookup*.py`, `ops/triton_ple.py` | **省 `53.7 GiB` HBM** 且反超 On-HBM PLE；`ple_conv 8.87→5.19 ms` (`7/7` 单测) | **省 `92 GiB` HBM**；`118k Prime -31.3%`；`ple_conv 7.85→4.6 ms` | **P0 立即合入**（纯 Python + Triton） |
| **C4** | **Tier P0-4（高优）** | `4404b9bc5` | `perf(qwen4): Zig-Zag TP-sharded LightningIndexerV2 for single-request prefill` | `models/qwen4_exp/lightning_indexer.py` | `LI-v2` **`7.34×`**；`16k -8.5%`, `128k90 -14.4%` | `LI-v2` **`~4×`**；`118k -583 ms`, `128k90 -99 ms` | **P0 立即合入**（纯 Python，逐位等价） |
| **C5** | **Tier P0-5（高优）** | `aa32a0a0c` | `perf(qwen4): persistent 2D-tiled Triton kernels for QSA RMSNorm+MRoPE, split-QKV MRoPE, QSA index/GBSA prep, and HC combine_final` | `ops/triton/linearnorm/{qsa,split_qkv}_rmsnorm_mrope.py`, `ops/triton/qwen4_exp/{qsa,gbsa_input_preparation,hc}.py` | `qsa_rmsnorm_mrope` **`4.90×`** (`-18.1 ms`)；总计 Prefill **`-55 ms`**, Decode `+4%`；`65/65` 单测 | `qsa_rmsnorm_mrope` **`4.90×`** (`-15.0 ms`)；总计 Prefill **`-65 ms`** | **P0 立即合入**（纯 Triton，零 C++） |
| **C6** | **Tier P0-6（高优）** | `99c73d8df` | `perf(qwen4): eliminate MTP hidden buffer functionalization copies and make SequenceParallel MMRS Dynamo-opaque (min_k=1024)` | `models/qwen4_exp/model.py`, `ops/mmrs.py` | 消除 Decode **`3× 335 MB TensorMove` (`-1.56 ms/step`, `+7%` Decode)**；`min_k=1024` 消除 `TP=8` 小 K 退化并在 PD `2P` (`K=3072`) 激活融合 MMRS！ | 消除 Decode **`3× 268 MB TensorMove` (`-1.30 ms/step`, `+9%` Decode)**；GDN/QSA MMRS (`K=1024`) 降 `-10 ms` | **P0 立即合入**（纯 Python，`59/59` `test_mmrs.py`） |
| **C7** | **Tier P1-1（可选独立 AscendC）** | `af5ca677c` | `perf(w4a8): add optional dual-model AscendC fused SwiGLU+DynamicQuant (K3 & OOD-safe K3_gl) for W4A8 MoE` | `models/qwen4_exp/ascendc/{__init__.py,build.sh,custom_ops.py,qwen4_ascendc_kernels.cpp}`, `quantization/methods/w4a8/w4a8.py` | 仅 **265 行**独立 AscendC；`N=640` **`8.71×`** (`114.8 vs 999.7 us`, `diff=0`)；含纯 PyTorch fallback & killswitch | `N=512` **`8.57×`** (`93.2 vs 799.2 us`, `diff=0`)；零 D2H OOD 安全 | **P1 可选 PR**（标准 `bisheng` 编译，零外部依赖） |

> C1–C6 仅依赖 Python、CANN 和 Triton。各项收益需要同配置消融实验才能拆分。**C7** 精简至 265 行零外部依赖的独立 AscendC，自带纯 PyTorch fallback 与 `VLLM_ASCEND_DISABLE_QWEN4_ASCENDC=1` 开关。

---

## 三、真实硬件 Profiler (`torch_npu.profiler` / `kernel_details.csv`) 差距铁证

为证明 `vllm-ascend@af5ca677c` 为何已逼近通用框架物理极限，以及与裸金属自研独立引擎 Wave A+B 之间每一毫秒差距的真实硬件根源，以下全部数据均直接采自同机 `torch_npu.profiler` (`kernel_details.csv` 扫描线区间并集，原始文件均存档在 `flash/profiles/vllm_ascend/` 与 `35b/profiles/vllm_ascend/`）：

### 3.1 Flash `TP=8` `16k` Prefill 硬件时间线对比（100% 毫秒归因）

| 硬件 Trace 文件 | NPU Wall | `busy_ms` (占比) | `exposed_hcom` | `idle_ms` | 关键内核实测 |
|---|---:|---:|---:|---:|---|
| Legacy 15-Commit (`vllm_flash_tp8_c15_sk0`) | `709.24 ms` | `497.95 ms` (`70.2%`) | `165.73 ms` | `45.57 ms` | `hcom_alltoallv_` **`88.48 ms`**, `_qsa_rmsnorm_mrope 22.97 ms`, `_ple_conv 8.87 ms` |
| **Reorg 7-Commit (`vllm_flash_tp8_reorg_c7_sk0`)** | **`620.88 ms`** (`-88.4 ms`!) | **`481.33 ms` (`77.5%`!)** | **`106.07 ms`** (`-59.7 ms`!) | **`33.48 ms`** | `hcom_alltoallv_` **`0.0 ms`**, `GBSA 85.61 ms`, `ChunkFwdH 43.87 ms`, `TGR 35.67 ms`, `QsaUnionInputs 18.39 ms` |
| Standalone Wave B2 (`flash_prefill_v14_waveB2_tp8_16k`) | `349.19 ms` | `293.99 ms` (`84.2%`) | `44.14 ms` | `11.06 ms` | `GBSA 17.4 ms` (`Hybrid TP2×CP4 nq=8`), `ChunkFwdH 42.66 ms`, `TGR 29.25 ms` |

**剩余 `271.7 ms` NPU Wall 差距（`620.9 - 349.2 ms`）100% 真实硬件归因**：

1. **`GenericBlockSparseAttention` 统一 TP8 (`nq=3`, 13 层含 MTP) vs 独立引擎离线 `Hybrid TP2×CP4` (`nq=8`, 12 层) (`+68.2 ms`)**：`85.61 ms` vs `17.4 ms`。*框架边界*：vLLM 通用 Paged KV Prefix Cache 要求 Prefill/Decode 共享统一 KV 头布局，动态重排 `Q-AllToAll` 已被实测证伪（`+103 ms` Flash / `+181 ms` 35B）。
2. **暴露 HCOM 差距 (`106.07 vs 44.14 ms`, `+61.9 ms`)**：`hcom_reduceScatter_` (`65.11 vs 28.78 ms`) + `hcom_allGather_` (`48.98 vs 43.51 ms`)，源于统一 `TP=8` (`K_local=768` 不适用 MMRS)、MTP Prefill 层通信及无独立引擎特化 MoE/HCOM 异流重叠。
3. **通用 Packed 多请求 `QsaUnionInputs` (`18.39 ms`) + `Transpose/Index` (`24.15 ms`) + `LightningIndexerV2` (`6.41 ms`) (`+36.5 ms`)**：vLLM 必须支持多请求 Packed Prefill 与前缀缓存页表；且实测独立引擎 `K6` 相对 CANN `qsa_union_inputs` 仅快 `1.15×`（`988.7 vs 1135.8 us`，总计仅 `~1.8 ms`）。
4. **100% OOD 安全全量 MoE 路由/Unpermute (`MoeGatingTopKHash 25.75 ms` + `MoeTokenUnpermute 12.47 ms` + `MoeInitRoutingV3 10.40 ms`) (`+29.0 ms`)**：保持完整 `active_num = T*K = 163,840`，杜绝 OOD 溢出截断。
5. **MTP Prefill 层 (+1 全层 + `lm_head`) + GDN 72-call 前缀对齐 Checkpoint 切分 (`+30.5 ms`)**：保障 128k90 完整前缀缓存无损复用与 MTP 推理。
6. **V1 调度/动态图发射间隙 (`idle +22.4 ms`) + `TextGatedResidual/combine_final/DynamicQuant` (`+23.2 ms`) (`+45.6 ms`)**。

- **合计**：`68.2 + 61.9 + 36.5 + 29.0 + 30.5 + 45.6 =` **`271.7 ms`（100.0% 闭环归因）**！

### 3.2 Flash `TP=8` `bs=16` Decode 硬件时间线对比（单步归一化，100% 毫秒归因）

| 硬件 Trace 文件 | 单步 NPU Wall | `busy_ms/step` (占比) | `exposed_hcom/step` | `idle_ms/step` | 关键内核/Step |
|---|---:|---:|---:|---:|---|
| Legacy 15-Commit (`c15_sk0`, 12 steps) | `42.21 ms` | `34.65 ms` (`82.1%`) | `4.08 ms` | `3.48 ms` | `TensorMove` **`1.62 ms/step`**, `SP+MC2 8.21 ms`, `GBSA 2.65 ms`, `TGR 3.51 ms` |
| **Reorg 7-Commit (`reorg_c7_sk0`, 13 steps)** | **`40.21 ms`** *(开 `sk=1` 降至 **`33.95 ms`**!)* | **`33.07 ms` (`82.2%`)** | **`3.87 ms`** | `3.27 ms` | **`TensorMove` `0.00 ms` (彻底消除!)**, `SP+MC2 8.19 ms`, `GBSA 2.65 ms`, `TGR 3.60 ms` |
| Standalone Wave A (`d14_final`, `DP2×TP4, MTP=5`) | `29.06 ms` | `26.05 ms` (`89.6%`) | `2.14 ms` | `0.87 ms` | `K14 V2 5.73 ms` (112 calls), `K13 GDN 2.29 ms`, Dense FIA `0.61 ms`, `AR 2.14 ms` |

**剩余单步差距（`sk=0` 差 `11.15 ms/step`，开启 `sk=1` 后收敛至仅 `5.65 ms/step`！）100% 真实硬件归因**：

1. **混部 `TP=8` SP + MC2 通信 (`8.19 ms/step`) vs 独立引擎 `DP2×TP4` (`2.14 ms/step`) (`+6.05 ms/step`)**：`hcom_allGather_` (`2.86 ms`) + `hcom_reduceScatter_` (`0.85 ms`) + `MoeDistributeDispatchV2/CombineV2` (`4.27 ms`) + `allReduce` (`0.21 ms`) = `8.19 ms/step`。*架构边界*：混部 `TP=8` 为兼顾 Prefill 低 TTFT 必须保持 8 卡 SP+MC2；切换至 PD 分离 `8D (DP4×TP2)` 后 8 卡 Decode 吞吐即跃升至 `6,243–6,467 tok/s`！
2. **Decode QSA `GBSA + LI-v2` (`2.65 + 0.51 = 3.16 ms/step`) vs 独立引擎短上下文 Dense FIA (`0.61 ms/step`) (`+2.55 ms/step`)**：*框架边界*：`FULL_DECODE_ONLY` ACLGraph 需以单张静态图覆盖 `[1..131072]` 全部长度，无法图内动态切换 Dense FIA。
3. **V1 动态批处理调度与步间发射间隙 (`3.27 vs 0.87 ms`, `+2.40 ms/step`)**。
4. **MTP 深度差异**：在真实随机 Prompt 集上实测 `MTP=5` 相对 `MTP=3`（`wave2b_mtp5_flash_tp8_sk0.json`：`1,177.4 tok/s @ 13.62 ms` vs `1,182.6 tok/s @ 13.61 ms`）在 `bs=16` 下因额外 2 轮 draft 步与更大验证批抵消了 `+0.43 tok/step` 接受率，因此 `vllm-ascend` 维持 `MTP=3`（`2.76 tok/step`，vs 独立引擎 `MTP=5` `3.24 tok/step` 的 `1.17×` 乘数）。
5. **注**：叠加 `static_kernel=1` 后，CANN 静态核缓存进一步压缩 `~6.2 ms/step` 动态发射与 GMM 开销，使 `vllm-ascend` 单步总时降至 **`33.95 ms/step` (`TPOT 12.30 ms`, `1,307.3 tok/s`)**——扣除上述 3 项不可打破的通用框架边界（SP/MC2 `+6.05 ms` + 静态图 GBSA `+2.55 ms` + V1 调度 `+2.40 ms` = **`11.0 ms/step`**）后，计算核效率已与独立引擎基本持平！

---

## 四、实测否决优化清单（完整 A/B 证据留档，绝不塞入社区分支）

| 否决项 | 实测存档 / 证据 | 否决原因 |
|---|---|---|
| **CATLASS `K14 V2` Out-of-Place Cube+AIV MIX HC** (`libqwen4_cubemix.so`) | `wave2b_k14_active_35b_tp4_sk0.json` & `wave2b_k14_active_flash_tp8_sk0.json` | 35B Decode 虽降 `-0.93 ms/step`（单并发 TPOT `7.05→6.58 ms`），但 Flash Decode 因冷 L2 `13.4 MB×96` 权重退化 `+1.6 ms/step` (`1,182.6→1,164.7 tok/s`)，且引入外部 CATLASS 头文件与 `0.8–1.3 GiB` 冗余 NZ 权重。 |
| **AscendC `K6` 替换 CANN `qsa_union_inputs`** | Die 15 实测微基准 | `16k` 仅快 `1.15×` (`988.7 vs 1135.8 us`，总计 `<2 ms`)，收益极薄且 CANN 现成算子已原生支持通用多请求 Packed Prefill。 |
| **Flash 混部 `bs=16` 开启 `MTP=5`** | `wave2b_mtp5_flash_tp8_sk0.json` | 精度仅 **`4/5`（Prompt 3 首字不匹配失败）**，且 `steady 1,177.4 tok/s @ TPOT 13.62 ms`（持平略低于 `MTP=3` 的 `1,182.6 tok/s @ 13.61 ms`），`bs=16` 下无净收益。 |
| **静态 `active_num` 截断 (`cap_mult`)** | 移出 `token_dispatcher.py` | 存在 OOD 路由倾斜溢出风险；恢复 100% OOD 安全全量 `active_num = T*K` 后结合 C2 `ALLGATHER` 与 C7 `K3_gl` 反而更快。 |
| **QSA KV-Head 副本组 `Q-AllToAll` Union GBSA** | `opt16_qsa_qa2a_{flash,35b}_sk0.json` | 12 层双向 AllToAll 与 4D 搬运开销远超 `nq` 翻倍收益（Flash `16k +103 ms`、35B `16k +181 ms`）。 |

---

## 五、迁移部署与实验命令

以下命令从仓库根目录执行。运行外部压测脚本时，将 `QWEN_EXPERIMENTS` 设为包含 `flash/` 的实验目录。此处仅保留命令，脚本及 EPLB 配置需另行准备。

1. **纯净补丁导出（仅 7 个原子 Commit，`vllm` 0 修改）**：
   ```bash
   git format-patch d74134525104d95262a61d1970d44152cb2c281a..af5ca677c -o /tmp/vllm_ascend_7prs/
   # 若仅合入纯 Python/CANN/Triton 的 6 个 Tier-P0 PR（零 C++ 编译依赖）：
   git format-patch d74134525104d95262a61d1970d44152cb2c281a..99c73d8df -o /tmp/vllm_ascend_p0_6prs/
   ```
2. **可选 AscendC 库编译（仅 C7 需要，标准 `bisheng` 4 秒完成，缺失时自动回退 PyTorch/CANN）**：
   ```bash
   bash vllm_ascend/models/qwen4_exp/ascendc/build.sh
   ```
3. **官方单测验证 (`131/131` PASS)**：
   ```bash
   ASCEND_RT_VISIBLE_DEVICES=0 pytest -q \
     tests/ut/ops/test_mmrs.py \
     tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qsa_rmsnorm_mrope.py \
     tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_split_qkv_rmsnorm_mrope.py \
     tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_triton_ple.py
   ```
4. **原实验命令用于复现 Flash 8 卡混部 & 16 卡 `4×2P+8D` PD 终版**：
   ```bash
   # Flash TP=8 混部（零 HBM CPU PLE + sk=1）
   python3 -u "$QWEN_EXPERIMENTS/flash/vllm_integration/scripts/run_coloc_eval.py" \
     --name reproduce_reorg_c7_flash_tp8_sk1 --dies 0,1,2,3,4,5,6,7 --port 18860 \
     --tp 8 --dp 1 --max-num-batched-tokens 16384 --num-spec 3 --cpu-offload-ple 1 --static-kernel 1 \
     --static-eplb-path "$QWEN_EXPERIMENTS/flash/vllm_integration/qwen4_flash_static_eplb_ep8.json" \
     --extra-add-cfg '{"gdn_internal_prefill_checkpoints": true}' --iters 3

   # Flash 16 卡 PD 分离（4x2P + 8D，全 16 卡零 HBM CPU PLE）
   python3 -u "$QWEN_EXPERIMENTS/flash/vllm_integration/scripts/run_opt_pd_4x2p_eval.py" \
     --name reproduce_reorg_c7_pd_4x2p_8d
   ```
