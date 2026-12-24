# Qwen3.8-27B W8A8C8 双拓扑（4-die / 2-die）昇腾 A3 性能优化总复盘报告

> 本报告归档于 Wave 1，范围截至 `b5d9af56f`。加入第 5 个优化提交后的测试数据和实现说明见[最终总结](../status_and_commits_summary.md)。

> **最终交付版本**：`vllm-ascend@b5d9af56f49be0278e726ae3328e0d4229ee0fdd`（分支 `opt/qwen38-27b-w8a8c8`，基于 `vllm-ascend@4ec488863837a0b4562a6217c302c3fa96652d9f`、`vllm@4cc0dd4cb95e7cbe783e2532778520cfda95b914`）
> **提交规范**：按相同优化方向合并为 **4 个干净逻辑提交**，作者与提交者统一为 `zhangshuai404 <451894026@qq.com>`（总改动 11 个文件，`+867 / -59` 行，隔离 `git worktree` 补丁重放通过）。
> **模型权重**：`/mnt/weight/Qwen3.8-27B-w8a8c8`（`Eco-Tech/Qwen3.8-27B-W8A8C8`，`index_sha256=89950de105bd4e51b8f64914e6dc5754fdadebc6156a450601f427f5a2ceda38`）
> **硬件与隔离约束**：Atlas 800I A3（`A3-syn-21`，`Ascend910_9382`），全程仅使用最后 4 die（4-die `12,13,14,15`；2-die `12,13`），严格未触碰 `0..11`。
> **精度结论**：4-die 与 2-die 在精确最终 HEAD 上均通过 **L1 零误差单测 + A5/开关回退单测 + L2/L3 严格贪心 5/5 短提示（32/32）与 3/3 长上下文（8K/16K/128K90 16/16）100% 逐 token 零误差校验**。

---

## 一、交付提交列表（4 个按方向合并的逻辑 Commit）

| 序号 | Commit SHA | 作者 | 优化方向与说明 |
|---:|---|---|---|
| 1 | `70e40adb0016` | `zhangshuai404 <451894026@qq.com>` | perf(ascend): accelerate lm_head with bit-exact FRACTAL_NZ and local TP argmax for greedy MTP draft |
| 2 | `6932396ca937` | `zhangshuai404 <451894026@qq.com>` | perf(ascend): pre-cache GemmaRMSNorm/mRoPE, share GDN dynamic quant, and hoist GDN per-step indices |
| 3 | `d5fbf544cb55` | `zhangshuai404 <451894026@qq.com>` | perf(ascend): fuse QFA INT8 PA_NZ KV/descale scatter and write quant_flash_attn output in place |
| 4 | `b5d9af56f49b` | `zhangshuai404 <451894026@qq.com>` | perf(ascend): eliminate row-linear/embedding AllReduce copies and add bit-exact adaptive prefill SP with INT8 AllGather/MMRS |

---

## 二、双拓扑核心优化收益总览（精确最终 HEAD vs 各自冻结 Tuned Stock）

| 维度 / 负载 | 4-die C8（TP=4，Phy-ID `12,13,14,15`） | 2-die C8（TP=2，Phy-ID `12,13`） |
|---|---|---|
| **8K/1K C=1 TTFT P50** | `615.65 → 554.97 ms` (**+9.86%**) | `824.99 → 749.13 ms` (**+9.20%**) |
| **8K/1K C=1 整波吞吐 / 单步耗时** | `156.44 → 166.14 tok/s` (**+6.20%**) / `20.31 ms` | `118.75 → 125.03 tok/s` (**+5.28%**) / `26.85 ms` |
| **16K/1K C=1 TTFT P50** | `1137.55 → 1003.13 ms` (**+11.82%**) | `1663.06 → 1463.34 ms` (**+12.01%**) |
| **16K/1K C=1 整波吞吐 / 单步耗时** | `142.98 → 153.07 tok/s` (**+7.06%**) / `20.42 ms` | `111.85 → 119.18 tok/s` (**+6.56%**) / `26.95 ms` |
| **128K90 ≤20 ms 达标容量** | `C=32: 1601.50 → 1813.55 tok/s` (**+13.24%**) | **`C=12 (711.30) → C=16 (837.27) tok/s`** (**+17.71% 并发档位跃升!**) |
| **128K90 目标点稳态 TPOT / 单步耗时** | `C=32`: `19.98 → 17.64 ms` (**+11.69%**) / `67.67 → 63.50 ms` (**+6.17%**) | `C=16`: `20.93 → 19.11 ms` (**+8.72%**) / `68.18 → 64.53 ms` (**+5.35%**) |
| **128K90 目标点 TTFT P50 / 整波吞吐** | `26811 → 25104 ms` (**+6.37%**) / `452.71 → 492.80 tok/s` (**+8.86%**) | `28034 → 26584 ms` (**+5.17%**) / `248.09 → 261.60 tok/s` (**+5.45%**) |
| **Decode 每步 Kernel 启动次数** | `2167 → 1666` (**-501 次/步，-23.1%**) | `2167 → 1666` (**-501 次/步，-23.1%**) |
| **严格贪心精度验收** | **5/5 短 + 3/3 长 100% 零误差** | **5/5 短 + 3/3 长 100% 零误差** |

---

## 三、分拓扑详细证据与补丁索引

- **4-die C8（TP=4，Phy-ID `12,13,14,15`）**：[review.md](../c8_4die/docs/review.md) | [ledger.json](../c8_4die/docs/ledger.json) | [acceptance.json](../c8_4die/docs/acceptance.json) | [A3/device.json](../c8_4die/docs/A3/device.json) | [exact_step_activation.txt](../c8_4die/vllm_port/final/profiles/out/exact_step_activation.txt)
- **2-die C8（TP=2，Phy-ID `12,13`）**：[review.md](../c8_2die/docs/review.md) | [ledger.json](../c8_2die/docs/ledger.json) | [acceptance.json](../c8_2die/docs/acceptance.json) | [A3/device.json](../c8_2die/docs/A3/device.json) | [exact_step_activation.txt](../c8_2die/vllm_port/final/profiles/out/exact_step_activation.txt)
- **补丁与验证日志**：[qwen38_27b_w8a8c8_a3_opt.patch](../patches/qwen38_27b_w8a8c8_a3_opt.patch) | 4-commit 系列 [4 个分项补丁](../patches/series/) | [patch_replay.log](../patches/patch_replay.log) | [dispatch_and_l1_tests.log](../patches/dispatch_and_l1_tests.log)
- **A2 兼容性状态**：本机无 A2 硬件，A2 实机验收保持 **待实机验证（Pending）**；代码层已通过 `HardwareCapability` 守卫并完成 A5/开关回退单测。
