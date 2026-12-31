# Qwen4-35B-A3B performance analysis

## Task overview, 2027-01-01 (Asia/Shanghai)

Started at 2027-01-01T00:54:52+08:00. The starting point is `ffggs/main` at `51133d998eea2dbfb16d14cadbcc75c7df652dd5`. The working branch is `qwen4_35b_perf_tune_qct_0101`.

### Fixed deployment

- The 14-shard `Qwen4-35B-A3B-w4a8c8` checkpoint uses Ascend quantization, BF16 activations and BF16 Mamba states. The model has 30 linear and 10 full attention layers, a PLE table and eight active routed experts per token.
- Four 64 GiB Ascend 910B3 devices run on one host. Prefill uses devices 0 and 1 with PP2, TP1 and DP1 in eager mode. Decode uses devices 2 and 3 with PP1, TP1, DP2 and EP2, with full decode graphs. MooncakeConnectorV2 transfers KV in LBHNC layout.
- Both stages use a 1,048,576-token context limit, 8,192-token batch budget, a 128-token prefix match unit and three MTP draft tokens in the target deployment. The sequence limits are 64 per prefill rank and 32 per decode rank. The container's shared memory limit was increased to 64 GiB to accommodate the shared decode embedding table.
- The environment uses vLLM `770a0d5eab903ce8c34f7fd24334cb190dabae94` (0.36.0), PyTorch 2.13.0+cpu, torch-npu 2.13.0.post1+dev20261216, CANN 9.3.0.P036 and Mooncake 0.3.14.post1. The launch scripts are in `tmp/launch/`.

### Measurement protocol

Use `aisbench_auto_tools_prefix` at `f232088f7c6ca2b89d46dc320e9e03914a64f547` with AISBench at `17e427c272756b56170ba2ffe5d917eed3d20e2a`. Use one GSM8K-based warmup outside the measurement window and 16 streaming requests at concurrency 16 in each measured run. Use greedy decoding and ignore EOS for performance measurements. Match effective input lengths including the native chat template. Keep each round's inputs identical across versions. Use three independent runs per scenario and extend noisy comparisons as needed.

| Scenario | Input tokens | Output tokens | Target prefix hit rate | Allowed measured range |
| --- | ---: | ---: | ---: | ---: |
| Prefill P1 | 16384 | 1 | 0% | 0–0.1% |
| Prefill P2 | 131072 | 1 | 0% | 0–0.1% |
| Prefill P3 | 131072 | 1 | 90% | 89–91% |
| Decode D1 | 16384 | 1024 | 100% | 99–100% or exactly 98.4375% at 1152-token alignment |
| Decode D2 | 131072 | 1024 | 100% | 99–100% |
| End-to-end E1 | 16384 | 1024 | 0% | 0–0.1% |
| End-to-end E2 | 131072 | 1024 | 50% | 49–51% |

Use a single shared prefix for nonzero targets. Compare actual uncached token counts and draft acceptance rates. Measure whole-service output and total throughput in tokens per second, mean TTFT and E2E in milliseconds, and mean TPOT in milliseconds per token where applicable. Require a reproducible gain above noise and reject sustained regressions outside noise. Pair MTP states within each comparison. The final accuracy evaluation uses three independent GPQA Diamond runs with MTP enabled, a generation limit of 131072, model sampling defaults and the highest supported thinking level. No reference accuracy was supplied.

### Deployment checks before measurement

`boot1` rejected BLHNC in layout negotiation. Both stages now use LBHNC as required by the unified allocator. With `pinned_mem_register:True`, the device reports in `tmp/runtime_logs/boot2/` identify `_prepare_rope_positions_kernel` on all four ranks during memory profiling. Removing the mapped-buffer option selected the existing copy fallback for staging. Dedicated PLE offload and decode sharing remain enabled. Both stages then completed memory profiling. Using `expandable_segments:True` across all comparisons isolates this environment correction from code changes.

Before the first measured request, both stages reported 1152-token scheduler blocks after Mamba page alignment, despite a 128-token hash unit. For D1 the final token must be recomputed. With full-block matching this permits exactly 14 complete scheduler blocks (16128 of 16384 tokens). With partial matching it permits 127 hash blocks (16256 tokens). The former is the sole additional allowed value below 99%. Compare only like-for-like hit counts. All 357 prompts, including warmups, matched their intended lengths through the prefill `/tokenize` API (`tmp/benchmark_data/tokenization.json`).
