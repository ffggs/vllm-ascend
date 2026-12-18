# vllm-ascend Qwen4 / Qwen3.8-Flash-Next 优化向昇腾 A2（910B）迁移交接文档

> **文档状态**：理论分析 + 源码逐行静态审计（尚未在 A2 实机执行）\
> **生成日期**：2026-12-15\
> **适用仓库**：`vllm-ascend`\
> **上游基线**：`main @ d74134525104d95262a61d1970d44152cb2c281a`\
> **目标分支**：`perf/qwen4-flash-next-a3-limit`（优化版本 `af5ca677c`，共 7 个原子 commit：`C1–C7`）\
> **适用模型**：`Qwen4-35B-A3B-w4a8`、`Qwen3.8-Flash-Next-w4a8`

---

## 1. 交接摘要（Executive Summary）

`perf/qwen4-flash-next-a3-limit` 分支在昇腾 910_93（A3）上完成的 7 个优化 commit（`C1–C7`）向昇腾 910B（A2）迁移的**整体适用性极高**：其中 `C1–C6` 均为纯 Python / CANN / Triton（零 C++ 编译），预计在 A2 上可直接复现 **90%+ 的相对加速比**。

| 分类 | 对应 Commit | 迁移处置建议 |
|---|---|---|
| **零修改直接可用** | **C1, C2, C4, C6(MTP)** | 零硬件假设或策略分支已天然隔离，直接合入即生效 |
| **P0 必改（通用化核数）** | **C3, C5** | 7 个 Triton 文件硬编码 `48` AIV 核数；在 48-AIV（910B2/B3）正常，但在 **40-AIV（910B4/B1）会退化为 `40+8` 双波尾延迟**，需改为动态 `get_vectorcore_num()` |
| **P1 需 A2 实机 A/B 复核** | **C6(MMRS)** | `HardwareProfile` 中 A2 已开启 `MM_REDUCE_SCATTER_BF16`，合入后会自动生效；因 A2 具备独立 SDMA，需实测校准 `min_k` 或决定开/关 |
| **建议 A2 默认关闭** | **C7（可选 AscendC K3/K3_gl）** | A3 上收益极低且 `sk=1` Decode 已绕过，首发设置 `VLLM_ASCEND_DISABLE_QWEN4_ASCENDC=1` 关闭即可 |

---

## 2. 仓库与分支基线信息

```bash
# 在 vllm-ascend 仓库根目录执行

# 查看 7 个原子提交（C1 -> C7）
git log --reverse --oneline d74134525..af5ca677c

# 建议基于该分支拉出 A2 适配分支开发，保留原 A3 分支不动
git checkout -b perf/qwen4-flash-next-a2-adapt perf/qwen4-flash-next-a3-limit
```

---

## 3. A2（910B）vs A3（910_93）软硬件差异与影响评估

| 维度 | Ascend 910B (A2) | Ascend 910_93 (A3) | 对本分支迁移的直接影响 |
|---|---|---|---|
| **达芬奇 ISA** | `dav-2201` (c220)，192 KB UB，`FRACTAL_NZ` | `dav-2201` (c220)，192 KB UB，`FRACTAL_NZ` | **指令级完全兼容**：所有 Triton kernel 与可选 AscendC（`--npu-arch=dav-2201`）无 ISA 障碍 |
| **AIC / AIV 物理核数** | **910B2 / 910B3**：24 AIC / **48 AIV**<br>**910B4 / 910B1**：20 AIC / **40 AIV** | 单 Die：24 AIC / **48 AIV** | **唯一硬编码适配点**：`C3` / `C5` 中 7 处硬编码 `48` 在 40-AIV A2 上会裂成 `40 + 8` 两波（尾波损失 ~15–20%），改为 `get_vectorcore_num()` 即可全系满血 |
| **互联拓扑与通信引擎** | 8 卡 HCCS 全互联（~200 GB/s 单向 / 392 GB/s 双向）+ **独立 SDMA 引擎** | 同卡双 Die SIO + 跨卡 HCCS，AIV / AI_CPU 驱动 HCCL | A2 原生 SDMA 不占用 AIV 核；`C6` 的 `MMRS`（`comm_mode="aiv"`）会与 AIV 抢核，因此在 A2 上必须实机 A/B 校准 `min_k` |
| **HBM 容量与带宽** | 64 GB HBM（~1.6 TB/s） | 单 Die 64 GB HBM（~1.6 TB/s） | `C3` 的 CPU UVA PLE 查找 + 异步预取在 A2 同样刚需（释放 HBM 且隐藏搬运延迟） |
| **`HardwareProfile` 策略** | `vllm_ascend/device/hardware_profile.py:442`<br>- `moe_comm_policy = CAPACITY_AND_EXPERT_DENSITY`<br>- **包含** `HardwareCapability.MM_REDUCE_SCATTER_BF16` | `vllm_ascend/device/hardware_profile.py:473`<br>- `moe_comm_policy = FUSED_OR_CAPACITY`<br>- **包含** `HardwareCapability.MM_REDUCE_SCATTER_BF16` | `C2` 改的 A3 MoE 策略分支与 A2 天然隔离（零冲突）；但 `C6` 的 **MMRS 会在 A2 上默认触发**，必须纳入实测 A/B |

---

## 4. `C1–C7` 逐 Commit 源码审计与迁移策略

| 序号 | Commit | 核心优化内容 | A2 兼容性 | 源码级评估与迁移建议 |
|---|---|---|---|---|
| **C1** | `251bdc61c` | GDN `disable_recompute=True` + PLE 内嵌 prefill checkpoint + QSA ring align + `Chunk*` static-kernel 黑名单 | ✅ **100% 兼容** | 修改位于 A2/A3 共用基类 `BaseDeviceAdaptor`（`vllm_ascend/device/device_op.py:1069`），纯算法与框架修复，直接合入 |
| **C2** | `2f88b7497` | `EP <= top_k` Prefill 选 `ALLGATHER` + **W4A8 Pre-AG INT8 动态量化** + 连续 3D 静态 EPLB 权重 | ✅ **100% 兼容** | 1) `ascend_forward_context.py:427` 仅影响 A3 的 `_select_fused_or_capacity_moe_comm_method`，A2 走 `CAPACITY_AND_EXPERT_DENSITY`（大 Prefill 本就选 ALLGATHER），无冲突；<br>2) `prepare_finalize.py:514`（W4A8 Pre-AG INT8 量化）和 `w4a8.py` 连续 3D 权重**直接命中 A2**，A2 W4A8 AllGather 通信量直接减半 |
| **C3** | `46915dd9b` | Persistent CPU UVA PLE lookup + Layer 0→2 异步预取 + persistent tiled `_ple_conv` | ⚠️ **需改核数（P0）** | `HostUvaBuffer` 与副流预取 A2 可用；但 3 个 Triton 文件硬编码 `48`（见第 5.1 节），改为 `get_vectorcore_num()` 后 40/48-AIV 全系满血 |
| **C4** | `4404b9bc5` | Zig-Zag TP 切分 `LightningIndexerV2` | ✅ **100% 兼容** | 纯 Python 索引重排（`vllm_ascend/models/qwen4_exp/lightning_indexer.py`），逐 bit 等价，直接合入 |
| **C5** | `aa32a0a0c` | 5 个 Persistent 2D-tiled Triton kernel（QSA RMSNorm+MRoPE / split-QKV MRoPE / GBSA prep / QSA index / HC combine） | ⚠️ **需改核数（P0）** | `split_qkv_rmsnorm_mrope.py:372` **已使用 `get_vectorcore_num()`**；其余 4 个文件硬编码 `48`（见第 5.1 节），统一改为动态核数即可 |
| **C6** | `99c73d8df` | ① 消除 MTP `3×335 MB TensorMove`（Dynamo-opaque buffer）；② SP `MMRS`（`min_k=1024`） | ① ✅ **100% 兼容**<br>② ⚠️ **需 A2 A/B（P1）** | ① `model.py` 中 `_mtp_hidden_buffer` 消除 Decode 显存拷贝，A2 必赢；<br>② `ops/mmrs.py` 因 A2 具备 `MM_REDUCE_SCATTER_BF16` 能力位会自动激活，需在 A2 实测开/关及校准 `min_k` |
| **C7** | `af5ca677c` | 可选 AscendC `K3` / `K3_gl`（W4A8 MoE SwiGLU+DynQuant） | ⚠️ **建议默认关闭** | `dav-2201` 可编译，`custom_ops.py` 有两处 `min(m, 48)`。在 A3 上收益极低且 `sk=1` Decode 已绕过，A2 首发设 `VLLM_ASCEND_DISABLE_QWEN4_ASCENDC=1` 关闭即可 |

---

## 5. 落地 A2 必改与核验清单

### 5.1 【P0 必改】将 7 处 Triton 硬编码 `48` 替换为动态 `get_vectorcore_num()`

`vllm-ascend` 已内置跨 A2/A3 核数查询接口（`vllm_ascend/ops/triton/triton_utils.py:69-103`），推荐统一封装辅助函数：

```python
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

def _get_max_aiv_blocks(default: int = 48) -> int:
    try:
        init_device_properties_triton()
        cores = int(get_vectorcore_num())
        return cores if cores > 0 else default
    except Exception:
        return default
```

需修改的 **全部位置清单**：

| Commit | 文件路径 | 当前硬编码代码 | 推荐改法 |
|---|---|---|---|
| **C3** | `vllm_ascend/ops/triton/qwen4_exp/ple_lookup.py` | `_MAX_PERSISTENT_BLOCKS = 48` | 在 `lookup()` 内调用 `_get_max_aiv_blocks()` 动态设置 `num_progs` |
| **C3** | `vllm_ascend/ops/triton/qwen4_exp/ple_lookup_quantized.py` | `_MAX_PERSISTENT_BLOCKS = 48` | 在 `lookup_quantized()` 内调用 `_get_max_aiv_blocks()` 动态设置 `num_progs` |
| **C3** | `vllm_ascend/ops/triton_ple.py` | `num_progs = min(48, num_t_tiles * num_c_tiles)` | `num_progs = min(_get_max_aiv_blocks(), num_t_tiles * num_c_tiles)` |
| **C5** | `vllm_ascend/ops/triton/linearnorm/qsa_rmsnorm_mrope.py` | `num_progs = min(48, total_tasks)` | `num_progs = min(_get_max_aiv_blocks(), total_tasks)` |
| **C5** | `vllm_ascend/ops/triton/qwen4_exp/gbsa_input_preparation.py` | `_GBSA_PREP_PERSISTENT_MAX_BLOCKS = 48` | 运行时读取 `_get_max_aiv_blocks()` |
| **C5** | `vllm_ascend/ops/triton/qwen4_exp/hc.py` | `_HC_COMBINE_FINAL_MAX_BLOCKS = 48` | 运行时读取 `_get_max_aiv_blocks()` |
| **C5** | `vllm_ascend/ops/triton/qwen4_exp/qsa.py` | `_QSA_PERSISTENT_MAX_BLOCKS = 48` | 运行时读取 `_get_max_aiv_blocks()` |
| **C7** *(可选)* | `vllm_ascend/models/qwen4_exp/ascendc/custom_ops.py` | `block_dim = min(m, 48)`（两处） | 若未来启用 C7，同步改为 `min(m, _get_max_aiv_blocks())`；首发直接关 C7 即可 |

> 注：同在 C5 的 `vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_mrope.py:372` 已使用 `core_num = get_vectorcore_num()`，无需修改。

---

### 5.2 【P1 实机复核】A2 上 `C6` 的 `MMRS` 收益与 `min_k` 阈值校准

- **涉及文件**：`vllm_ascend/models/qwen4_exp/model.py`（传入 `min_k=1024`）与 `vllm_ascend/ops/mmrs.py`。
- **关注点**：
    - `HardwareProfile` 中 `AscendDeviceType.A2` 包含 `HardwareCapability.MM_REDUCE_SCATTER_BF16`，因此 `C6` 合入后 **MMRS 会在 A2 上自动激活**。
    - A2 的通信走独立 SDMA 引擎，而 `MMRS` 走 AIV 融合；不同序列长度（8k / 16k / 128k90）和 TP 度（TP=4 / TP=8）下净收益可能与 A3 不同。
- **验证动作**：在 A2 上对 `8k/1k`、`16k/1k`、`128k/1k (90% hit)` 跑一次 `MMRS=ON (min_k=1024)` vs `MMRS=OFF` 的 TTFT 与 `kernel_details.csv` 对比；若 A2 为负收益，可扫描 `min_k = 2048 / 4096` 或按 `get_ascend_device_type() == AscendDeviceType.A2` 区分配置。

---

## 6. 环境变量开关与 A2 首发推荐配置

| 环境变量 | 默认值 | 对应 Commit 与含义 | A2 首发建议 |
|---|---|---|---|
| `VLLM_ASCEND_DISABLE_QWEN4_ASCENDC` | `0` | 设为 `1` 关闭 **C7** AscendC K3/K3_gl，回退 PyTorch/CANN | **建议设为 `1`**（零编译开销、零风险） |
| `VLLM_ASCEND_QSA_TP_SHARD_LI` | `1` | **C4** Zig-Zag TP-sharded `LightningIndexerV2` | **保持 `1`**（开启） |
| `VLLM_ASCEND_PLE_ASYNC_PREFETCH` | `1` | **C3** CPU UVA PLE Layer 0→2 异步预取 | **保持 `1`**（开启） |
| `VLLM_ASCEND_STATIC_EPLB_COMPACT_AG` | `auto` | **C2** 静态 EPLB 紧凑 AllGather | **保持 `auto`** |
| `VLLM_ASCEND_FORCE_PREFILL_ALLTOALL` | `0` | 仅作用于 A3 `FUSED_OR_CAPACITY` 分支 | A2 无影响，无需设置 |

---

## 7. A2 实机分阶段验收 SOP

### 阶段 0：芯片型号与核数确认（5 分钟）

```bash
# 1. 确认 A2 具体 SKU（区分 48-AIV 的 910B2/B3 与 40-AIV 的 910B4/B1）与互联拓扑
npu-smi info
npu-smi info -t topo

# 2. 验证 Triton 与运行时物理核数探测
python3 -c "
import torch, torch_npu
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton, get_aicore_num, get_vectorcore_num, get_ub_size_bytes
init_device_properties_triton()
print('device_type:', get_ascend_device_type())
print('aicore:', get_aicore_num(), 'vectorcore:', get_vectorcore_num(), 'ub_bytes:', get_ub_size_bytes())
"
```

### 阶段 1：A2 同配置基线采集 & P0 补丁合入（半天）

1. **严格同配置采 A2 基线**（在 `main @ d74134525104d95262a61d1970d44152cb2c281a` 上，严禁跨卡数/跨部署形态混比）：
   - **Prefill TTFT**：`8k/1k`、`16k/1k`、`128k/1k (90% cache hit)`
   - **Decode 吞吐**：`BS=16` 稳态 TPOT 与吞吐
   - **PD 分离**（如部署）：`16k/1k`、`128k/1k (90% cache hit)` 加大并发至 `TPOT <= 20 ms` 的总输入/输出吞吐
2. **合入 P0 动态核数补丁**：完成第 5.1 节 7 处 Triton 核数替换，设置 `VLLM_ASCEND_DISABLE_QWEN4_ASCENDC=1`。
3. **精度门禁（先精度、后性能）**：
   - 首 token logits 与基线比对（`cos_sim > 0.999`）+ 贪婪多 token 一致性；
   - **必测长文精度**（`16k` 与 `128k90` 多样化自然文本，验证 `C4 Zig-Zag LI` 与 `C6 SP+MMRS` 在长序列下的端到端正确性）。

### 阶段 2：关键 A/B 消融与 Profiler 留档（半天）

1. **主线端到端对比**：`Baseline (d74134525)` vs `C1–C6 (C7=OFF, 动态核数)`，记录全部 Prefill / Decode / PD 分离指标。
2. **MMRS 专项 A/B**：对比 `C6 MMRS=ON` vs `MMRS=OFF`（并按需测 `min_k = 1024 / 2048 / 4096`），用 `kernel_details.csv` 区间并集分析确认通信与 AIV 占用变化（可复用 原实验环境中的 `analyze_trace.py`）。
3. **40-AIV 专项对比**（若测试机为 910B4/B1）：记录改 `get_vectorcore_num()` 前后 `C3 + C5` Triton kernel 的耗时差，作为社区 PR 跨型号通用性实测依据。

### 阶段 3：回滚与社区 PR 建议

- **快速止血**：如遇异常，可通过第 6 节环境变量逐项关闭 `C7 / C4 / C3 异步预取` 快速定位，无需回退代码。
- **上游社区化**：建议将第 5.1 节的 `get_vectorcore_num()` 改动直接折回原 `C3`、`C5` commit 中，使 PR 原生兼容 A2（40/48-AIV）与 A3（48-AIV）。

---

## 8. 参考文件索引

- 仓库内关键源码：
    - `vllm_ascend/device/hardware_profile.py`（A2/A3 能力位与 MoE 通信策略）
    - `vllm_ascend/device/device_config.py`（`get_ascend_device_type()`）
    - `vllm_ascend/ops/triton/triton_utils.py`（`get_vectorcore_num()` / `get_aicore_num()` / `get_ub_size_bytes()`）
    - `vllm_ascend/ops/mmrs.py`、`vllm_ascend/models/qwen4_exp/model.py`（SP `MMRS` 与 MTP buffer）
    - `vllm_ascend/ops/fused_moe/prepare_finalize.py`、`vllm_ascend/quantization/methods/w4a8/w4a8.py`（W4A8 Pre-AG INT8 与连续 3D 权重）
- 配套报告与工具脚本：
    - A3 优化总结报告：[综合汇报](qwen4-flash-ascend-optimization-report.html)
    - 性能/精度压测与 Trace 分析脚本：原实验环境中的 `skills/ascend-limit-to-vllm/`（未随本目录归档）
