# Qwen3.8-27B W8A8C8 性能资料

[优化总结与实测结果](status_and_commits_summary.md)汇总了 5 个优化提交、启用条件和性能变化。下表按测试配置区分两轮结果。混部均使用 MTP 4，PD 分离的 2P2D 最终配置使用 MTP 3。

| 测试 | 4-die | 2-die |
|---|---|---|
| Wave 2 混部基线，`mbt=32768` | [Stock](c8_4die_v2/stock/tuned.json) | [Stock](c8_2die_v2/stock/tuned.json) |
| Wave 2 优化，`63c8738fc` | [优化版](c8_4die_v2/vllm_port/final/optimized.json) | [优化版](c8_2die_v2/vllm_port/final/optimized.json) |
| 2K/200，三轮中位数 | C=64 [基线](c8_4die_v2/stock/bench_2k200_c64.json) · [优化](c8_4die_v2/vllm_port/final/bench_2k200_c64.json) | C=32 [基线](c8_2die_v2/stock/bench_2k200_c32.json) · [优化](c8_2die_v2/vllm_port/final/bench_2k200_c32.json) |
| Wave 1 混部基线，`mbt=16384` | [Stock](c8_4die/stock/tuned.json) | [Stock](c8_2die/stock/tuned.json) |
| Wave 1 优化，`b5d9af56f` | [结果](c8_4die/vllm_port/final/final.json) · [报告](c8_4die/docs/review.md) | [结果](c8_2die/vllm_port/final/final.json) · [报告](c8_2die/docs/review.md) |
| Wave 1 算子统计 | [4-die](c8_4die/vllm_port/final/profiles/out/exact_step_activation.json) | [2-die](c8_2die/vllm_port/final/profiles/out/exact_step_activation.json) |

- [最终版补丁](patches_v2/)包括 5 个分项补丁和[统一补丁](patches_v2/all_changes_unified.patch)。[Wave 1 报告](docs/review.md)与[旧版补丁](patches/)只覆盖前 4 个提交，两套补丁都以 `4ec488863` 为起点，任选一套使用。
- [AscendC 算子测试](custom_ops_v2/test_l1_0ulp.py)与[34 组结果](custom_ops_v2/l1_0ulp_results.txt)用于核对量化和残差输出。运行测试需要已编译并安装该版本的 AscendC 算子、配套依赖及可用 NPU。
- GPQA Diamond 包括[基线](gpqa_diamond/baseline_4die/baseline_4die_summary.json)、[优化版](gpqa_diamond/candidate_4die_v2/candidate_4die_v2_summary.json)和[配对分析](gpqa_diamond/verify_accuracy_v2.json)。
- [PD 调度脚本](pd_2k200/run_pd_bench.py)调用[2K/200 压测脚本](bench_2k200.py)。[2P2D 目录](pd_2k200/2p2d/)包含 8 组调参记录和[三轮正式测试](pd_2k200/2p2d/final_opt/summary.json)。

## 使用说明

测试脚本沿用实验环境中的设备、端口、模型及语料路径。运行前请检查本机设置和可用资源。PD 脚本会启动推理服务，使用仓库 [PD 示例目录](../examples/disaggregated_prefill_v1/) 中的代理程序。独立运行压测脚本时可用 `--tokenizer` 和 `--corpus-path` 指向本地分词器和非空语料目录。

这里保留了测试报告、统计数据、运行脚本和补丁。模型权重、基准题库、输入语料、运行环境与二进制产物需另行准备。JSON、文本日志和补丁保留归档内容，内部的绝对路径记录当时的运行环境。报告链接已改为仓库路径，PD 脚本从本目录定位压测脚本，L1 测试仅在直接执行时运行，避免导入时占用设备。大型 JSON 可下载后查看。

## 文件清单

### Wave 2 混部

- [`c8_2die_v2/stock/bench_2k200_c32.json`](c8_2die_v2/stock/bench_2k200_c32.json)
- [`c8_2die_v2/stock/tuned.json`](c8_2die_v2/stock/tuned.json)
- [`c8_2die_v2/vllm_port/final/bench_2k200_c32.json`](c8_2die_v2/vllm_port/final/bench_2k200_c32.json)
- [`c8_2die_v2/vllm_port/final/optimized.json`](c8_2die_v2/vllm_port/final/optimized.json)
- [`c8_4die_v2/stock/bench_2k200_c64.json`](c8_4die_v2/stock/bench_2k200_c64.json)
- [`c8_4die_v2/stock/tuned.json`](c8_4die_v2/stock/tuned.json)
- [`c8_4die_v2/vllm_port/final/bench_2k200_c64.json`](c8_4die_v2/vllm_port/final/bench_2k200_c64.json)
- [`c8_4die_v2/vllm_port/final/optimized.json`](c8_4die_v2/vllm_port/final/optimized.json)

### 算子、GPQA 与 PD

- [`bench_2k200.py`](bench_2k200.py)
- [`custom_ops_v2/l1_0ulp_results.txt`](custom_ops_v2/l1_0ulp_results.txt)
- [`custom_ops_v2/test_l1_0ulp.py`](custom_ops_v2/test_l1_0ulp.py)
- [`gpqa_diamond/baseline_4die/baseline_4die_summary.json`](gpqa_diamond/baseline_4die/baseline_4die_summary.json)
- [`gpqa_diamond/candidate_4die_v2/candidate_4die_v2_summary.json`](gpqa_diamond/candidate_4die_v2/candidate_4die_v2_summary.json)
- [`gpqa_diamond/verify_accuracy.json`](gpqa_diamond/verify_accuracy.json)
- [`gpqa_diamond/verify_accuracy_v2.json`](gpqa_diamond/verify_accuracy_v2.json)
- [`pd_2k200/2p2d/final_opt/summary.json`](pd_2k200/2p2d/final_opt/summary.json)
- [`pd_2k200/2p2d/tune_opt_pmbt16384_mtp4_peager/summary.json`](pd_2k200/2p2d/tune_opt_pmbt16384_mtp4_peager/summary.json)
- [`pd_2k200/2p2d/tune_opt_pmbt16384_mtp4_peager_layerwise/summary.json`](pd_2k200/2p2d/tune_opt_pmbt16384_mtp4_peager_layerwise/summary.json)
- [`pd_2k200/2p2d/tune_opt_pmbt16384_mtp5_peager/summary.json`](pd_2k200/2p2d/tune_opt_pmbt16384_mtp5_peager/summary.json)
- [`pd_2k200/2p2d/tune_opt_pmbt32768_mtp4_peager/summary.json`](pd_2k200/2p2d/tune_opt_pmbt32768_mtp4_peager/summary.json)
- [`pd_2k200/2p2d/tune_opt_pmbt4096_mtp4_peager_layerwise/summary.json`](pd_2k200/2p2d/tune_opt_pmbt4096_mtp4_peager_layerwise/summary.json)
- [`pd_2k200/2p2d/tune_opt_pmbt8192_mtp3_peager_layerwise/summary.json`](pd_2k200/2p2d/tune_opt_pmbt8192_mtp3_peager_layerwise/summary.json)
- [`pd_2k200/2p2d/tune_opt_pmbt8192_mtp4_peager/summary.json`](pd_2k200/2p2d/tune_opt_pmbt8192_mtp4_peager/summary.json)
- [`pd_2k200/2p2d/tune_opt_pmbt8192_mtp4_peager_layerwise/summary.json`](pd_2k200/2p2d/tune_opt_pmbt8192_mtp4_peager_layerwise/summary.json)
- [`pd_2k200/run_pd_bench.py`](pd_2k200/run_pd_bench.py)

### 最终版补丁

- [`patches_v2/0001-perf-ascend-accelerate-lm_head-with-bit-exact-FRACTA.patch`](patches_v2/0001-perf-ascend-accelerate-lm_head-with-bit-exact-FRACTA.patch)
- [`patches_v2/0002-perf-ascend-pre-cache-GemmaRMSNorm-mRoPE-share-GDN-d.patch`](patches_v2/0002-perf-ascend-pre-cache-GemmaRMSNorm-mRoPE-share-GDN-d.patch)
- [`patches_v2/0003-perf-ascend-fuse-QFA-INT8-PA_NZ-KV-descale-scatter-a.patch`](patches_v2/0003-perf-ascend-fuse-QFA-INT8-PA_NZ-KV-descale-scatter-a.patch)
- [`patches_v2/0004-perf-ascend-eliminate-row-linear-embedding-AllReduce.patch`](patches_v2/0004-perf-ascend-eliminate-row-linear-embedding-AllReduce.patch)
- [`patches_v2/0005-perf-ascend-add-0-ULP-AscendC-fused-dynamic-quant-op.patch`](patches_v2/0005-perf-ascend-add-0-ULP-AscendC-fused-dynamic-quant-op.patch)
- [`patches_v2/all_changes_unified.patch`](patches_v2/all_changes_unified.patch)

### Wave 1 报告与补丁

- [`docs/review.md`](docs/review.md)
- [`patches/dispatch_and_l1_tests.log`](patches/dispatch_and_l1_tests.log)
- [`patches/patch_replay.log`](patches/patch_replay.log)
- [`patches/qwen38_27b_w8a8c8_a3_opt.patch`](patches/qwen38_27b_w8a8c8_a3_opt.patch)
- [`patches/series/0001-perf-ascend-accelerate-lm_head-with-bit-exact-FRACTA.patch`](patches/series/0001-perf-ascend-accelerate-lm_head-with-bit-exact-FRACTA.patch)
- [`patches/series/0002-perf-ascend-pre-cache-GemmaRMSNorm-mRoPE-share-GDN-d.patch`](patches/series/0002-perf-ascend-pre-cache-GemmaRMSNorm-mRoPE-share-GDN-d.patch)
- [`patches/series/0003-perf-ascend-fuse-QFA-INT8-PA_NZ-KV-descale-scatter-a.patch`](patches/series/0003-perf-ascend-fuse-QFA-INT8-PA_NZ-KV-descale-scatter-a.patch)
- [`patches/series/0004-perf-ascend-eliminate-row-linear-embedding-AllReduce.patch`](patches/series/0004-perf-ascend-eliminate-row-linear-embedding-AllReduce.patch)

### Wave 1 4-die

- [`c8_4die/docs/A3/device.json`](c8_4die/docs/A3/device.json)
- [`c8_4die/docs/acceptance.json`](c8_4die/docs/acceptance.json)
- [`c8_4die/docs/ledger.json`](c8_4die/docs/ledger.json)
- [`c8_4die/docs/review.md`](c8_4die/docs/review.md)
- [`c8_4die/standalone/ranking_summary.json`](c8_4die/standalone/ranking_summary.json)
- [`c8_4die/stock/tuned.json`](c8_4die/stock/tuned.json)
- [`c8_4die/vllm_port/P1_lmhead_nz_local_argmax/final.json`](c8_4die/vllm_port/P1_lmhead_nz_local_argmax/final.json)
- [`c8_4die/vllm_port/P3_bitexact_7opts/final.json`](c8_4die/vllm_port/P3_bitexact_7opts/final.json)
- [`c8_4die/vllm_port/P4_inplace_ar_gdn_hoist/final.json`](c8_4die/vllm_port/P4_inplace_ar_gdn_hoist/final.json)
- [`c8_4die/vllm_port/P5_adaptive_prefill_sp_v2/final.json`](c8_4die/vllm_port/P5_adaptive_prefill_sp_v2/final.json)
- [`c8_4die/vllm_port/final/comparison.json`](c8_4die/vllm_port/final/comparison.json)
- [`c8_4die/vllm_port/final/final.json`](c8_4die/vllm_port/final/final.json)
- [`c8_4die/vllm_port/final/profiles/out/exact_step_activation.json`](c8_4die/vllm_port/final/profiles/out/exact_step_activation.json)
- [`c8_4die/vllm_port/final/profiles/out/exact_step_activation.txt`](c8_4die/vllm_port/final/profiles/out/exact_step_activation.txt)

### Wave 1 2-die

- [`c8_2die/docs/A3/device.json`](c8_2die/docs/A3/device.json)
- [`c8_2die/docs/acceptance.json`](c8_2die/docs/acceptance.json)
- [`c8_2die/docs/ledger.json`](c8_2die/docs/ledger.json)
- [`c8_2die/docs/review.md`](c8_2die/docs/review.md)
- [`c8_2die/standalone/ranking_summary.json`](c8_2die/standalone/ranking_summary.json)
- [`c8_2die/stock/tuned.json`](c8_2die/stock/tuned.json)
- [`c8_2die/vllm_port/P1_lmhead_nz_local_argmax/final.json`](c8_2die/vllm_port/P1_lmhead_nz_local_argmax/final.json)
- [`c8_2die/vllm_port/P2_all6_verified/suite.raw.json`](c8_2die/vllm_port/P2_all6_verified/suite.raw.json)
- [`c8_2die/vllm_port/P3_bitexact_7opts/final.json`](c8_2die/vllm_port/P3_bitexact_7opts/final.json)
- [`c8_2die/vllm_port/P4_inplace_ar_gdn_hoist/final.json`](c8_2die/vllm_port/P4_inplace_ar_gdn_hoist/final.json)
- [`c8_2die/vllm_port/P5_adaptive_prefill_sp_v2/final.json`](c8_2die/vllm_port/P5_adaptive_prefill_sp_v2/final.json)
- [`c8_2die/vllm_port/final/comparison.json`](c8_2die/vllm_port/final/comparison.json)
- [`c8_2die/vllm_port/final/final.json`](c8_2die/vllm_port/final/final.json)
- [`c8_2die/vllm_port/final/profiles/out/exact_step_activation.json`](c8_2die/vllm_port/final/profiles/out/exact_step_activation.json)
- [`c8_2die/vllm_port/final/profiles/out/exact_step_activation.txt`](c8_2die/vllm_port/final/profiles/out/exact_step_activation.txt)
