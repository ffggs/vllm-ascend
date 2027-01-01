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

### Operator compatibility and preliminary checks

In `boot3`, the first prefill request failed in `prepare_qsa_union_batches` with EZ1001. The image's Ascend 910B ops-transformer package at `0e2def7e7b988758c573bc194899335ee173ce8c` rejects INT8 Union metadata with an eight-row query block. The failure occurs before the model can answer, so a successful health check alone is insufficient. A temporary dispatch to the existing packed INT8 path (`tmp/runtime_logs/boot4/fallback.diff`) returned the expected answer to a short arithmetic prompt, with 29 of 30 prompt tokens supplied externally to decode and 23 accepted tokens out of 33 proposed. The probe was removed before measurement.

For the original Union implementation, the prefill process uses the 2026-12-31 build of `cann-910b-ops-transformer_9.3.0_linux-aarch64.run` from Ascend CI, commit `c32f037fc9ed496a49f5e99d7cfac41ea6c16811`, SHA256 `a87195aa53e5d87fe8057277b693016baa18f403a6e351ed0faa0f622cf800f2`. `tmp/launch/producer` applies task-local mounts in a private namespace, including the Python bindings, opapi, host library, kernel binaries and configurations. Decode continues to use the original package and packed INT8 attention. The Ascend extension was built at `7d31815b9`. Reviewing `csrc` against the baseline showed native operator changes for HiSparse and LoRA only, both inactive here. The Qwen4 model unit suite passed all 734 tests (`tmp/test_results/baseline_qwen4.log`).

`tmp/test_results/accuracy/budget.json` records the GPQA Diamond input lengths with thinking set to `xhigh`. The largest of 198 prompts is 2,812 tokens. Including 131,072 output tokens and three draft positions gives 117 scheduler blocks per sequence. Each decode rank supports 20 such sequences, and prefill supports at least 49. Recheck these limits before using a batch size of 40 for the final evaluation.

### End-to-end baseline validation

`boot5` uses the unmodified inference tree at the task baseline. The live P and D worker library inodes matched their respective operator packages. The short request returned the same answer as the diagnostic path and the 16K prefill completed. `tmp/runtime_logs/boot5/` holds the P logs and launch snapshot. The running D and proxy logs start in `tmp/runtime_logs/boot3/`.

For this hybrid model, Mooncake truncates the last prompt token in `mooncake/base_scheduler.py` and `mooncake/utils.py` so decode can replay it. For 16 requests of length L, the P prefix-query counter must increase by `16 * (L - 1)`. Use the P counter ratio directly. Verify the full `16 * L` against both the D prompt counter and AISBench. In the first D1 round, prefill reused 16,256 tokens and computed 127 per request. This confirms partial prefix matching with the configured 128-token unit. The full-block exception was unnecessary. `tmp/tools/audit.py` checks the individual request texts, lengths, success counts, peak concurrency, timing rows and aggregate throughputs against the raw files.

The first P1 invocation (`tmp/benchmark_data/first-p1-check/`) checked the measurement setup. `VLLMCustomAPIChatStream` sets `stream=True` in the constructor but the static sweep checker complained about a missing explicit flag. Set it explicitly in the benchmark template for all subsequent comparisons. Exclude this first invocation from formal comparisons and collect another independent round. A single-token output has no TPOT. The tool's 99999 placeholder must be rendered as N/A.

Use P1 input sets 2, 3 and 4 for paired measurements. The replacement set's 17 prompts were separately verified through the prefill tokenizer (`tmp/benchmark_data/tokenization-extra.json`). All other scenarios use sets 1, 2 and 3.

### Target deployment baseline

All 336 measured requests succeeded across 21 independent invocations. Values are arithmetic means across three runs per scenario. Ranges show the minimum and maximum run means. Decode reported proposals even for one-token requests, with zero accepted draft tokens in those windows. No second output token exists for measuring TPOT. The same cached token counts were observed across the three runs of each scenario. Raw AISBench, per-request checks and P/D counters are under `tmp/benchmark_data/base/<scenario>/<set>/`, with the audit summary in `verified.txt` and stage means in `stages.txt`.

| Scenario | TTFT (ms) | TPOT (ms/token) | Output (tokens/s) | Total (tokens/s) | E2E (ms) | Draft acceptance | Measured prefix hits | Runs and ranges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Prefill 16K/1, pc 0%, c16 | 8360.7 | N/A | 1.1086 | 18164.2 | 8361.2 | 0.00% | 0.0000% | 3 runs, TTFT 7986.9–8565.6 |
| Prefill 128K/1, pc 0%, c16 | 57073.0 | N/A | 0.1518 | 19892.1 | 57073.4 | 0.00% | 0.0000% | 3 runs, TTFT 54642.3–58604.2 |
| Prefill 128K/1, pc 90%, c16 | 10793.7 | N/A | 0.9258 | 121347.2 | 10794.1 | 0.00% | 89.9421% | 3 runs, TTFT 9651.1–11491.9 |
| Decode 16K/1K, pc 100%, c16 | 1995.3 | 11.97 | 1112.1395 | 18906.4 | 14234.0 | 71.42% | 99.2248% | 3 runs, TTFT 1744.1–2237.9, TPOT 10.50–13.40, output 1053.37–1180.67 |
| Decode 128K/1K, pc 100%, c16 | 2651.8 | 14.70 | 827.7749 | 106783.0 | 17658.8 | 57.33% | 99.9031% | 3 runs, TTFT 2454.8–2837.2, TPOT 11.70–18.10, output 604.13–1102.54 |
| End-to-end 16K/1K, pc 0%, c16 | 8671.4 | 11.63 | 574.1315 | 9760.2 | 20560.9 | 65.00% | 0.0000% | 3 runs, TTFT 8134.3–8994.2, TPOT 11.40–11.90, output 482.18–637.35 |
| End-to-end 128K/1K, pc 50%, c16 | 33789.8 | 9.67 | 233.8016 | 30160.4 | 43702.3 | 68.07% | 49.9027% | 3 runs, TTFT 32159.5–34820.3, TPOT 9.50–9.80, output 225.48–238.69 |

### Initial bottleneck assessment

The first complete pass covered all seven scenarios with MTP3 enabled. The service completed all 112 measured requests at peak concurrency 16. `tmp/tools/stages.py` computes stage means from differences in histogram sums and counts. Queueing includes the effect of requests competing for a busy prefill stage, so it cannot be treated as independently recoverable host work. The observed stage budgets favor reducing the service time of each prefill batch. Inspect pipeline idle time and per-layer costs before changing scheduling or individual kernels. The second priority is decode verification and draft cost per step, accounting for acceptance.

## PT-20270101-01 Prefill pipeline and layer execution

Started 2027-01-01T01:51:44+08:00. Passed single-item validation 2027-01-01T05:04:12+08:00. Implementation `0344d8ffedc1ac6169877a346a2886502c6f0af9`.

P2 round 1 spent 45.81 s in the prefill queue and 8.16 s in prefill execution on average. The decode server accounted for 0.29 s of the 54.64 s client TTFT. In round 2 these values were 49.18 s, 8.76 s, 0.29 s and 58.60 s. For E2 round 1, the prefill server alone accounted for 31.76 s of the 32.16 s TTFT. In P3 rounds 1 and 2 the computed prompt counts were identical at 210,928, with the same 334,576 external hits on decode. Prefill execution and queueing explain 1.80 s of the 1.84 s difference between client TTFTs. A dynamic trace using separate diagnostic requests will distinguish stage imbalance, host dispatch gaps and device costs.

### Profile and isolation plan

Five diagnostic steps per input length in `tmp/profiling/trace1/p` included 75 `_gather_ssm_states_kernel` launches on each pipeline rank. At 16K these took 173.73 and 168.58 ms in total, ahead of the residual mixer. At 128K they took 89.77 and 90.20 ms. Sparse attention and its indexer together occupied 580.7 ms on the first rank at 128K. HCCL waits include forward dependencies and profiler startup skew. Reducing work on both ranks is a more direct first target than redistributing a layer and its state across the pipeline.

`attention/gdn.py` gathers the physical initial states for prefill, including checkpointed chunks. For BF16 `[5884, 32, 128, 128]` the kernel reads a row predicate and applies it to every element. The device scalar ratio was about 0.987 in a representative gather. In standalone device traces (`tmp/profiling/state1`) replacing this mask with a tile-wide branch took median device time from 1171.1 to 5.7 µs for one row, 2455.5 to 7.8 µs for two and 10449.8 to 19.2 µs for eight, each over 15 calls. The last case included two zero rows. The independent eager wrapper test used BF16 pages padded by 64 elements with INT32 IDs and a BOOL vector. Graph replay timings did not reproduce the baseline slowdown. The measured producer runs eager, so only eager data motivates this candidate.

Use P1, P2 and P3 as targets, with mean TTFT primary and both service throughputs protected. Compare matched MTP-off versions first, then check all three under MTP3. The pure recurrent decode path does not call this gather. The full MTP3 suite will check indirect effects on mixed traffic. Preserve the existing grid, public wrappers, state stride and dtype conversion. Test fresh, cached, strided and repeated selections, partial tiles and checkpoint handling, then verify stage counters and the actual kernel in the running model.

### Correctness and first-launch checks

`isolate0` used the unmodified inference tree with both speculative configurations set to `None`. All 144 measured requests passed and draft counters were absent. After stopping both engines, only the gather kernel in `ops/triton/mamba/state_index.py` changed. Both stores retain the tail mask. The copy branch keeps the 64-bit physical offset. The condition depends on a device value and adds no compile-time parameters, persistent buffers or synchronization. Launch geometry, metadata validation, output allocation, conversion and scatter are unchanged.

The Ascend 910B3 run with the same prefill operator package passed all 47 applicable tests in `test_mamba_state_index.py`, `test_gdn_checkpoint_states.py` and `test_gdn_block_packed_states.py`. Seven A5-only CHUNK32 tests self-skipped. The new test checks strided, repeated page selections and a predicate flip between two calls using the 32-head BF16 layout. Both outputs and the entire cache allocation matched exactly. Logs are in `tmp/test_results/ssm/npu.log`. The first unit run with hardware Triton active passed 1,623 tests but the source introspection checks on aligned indices and the upstream grammar decorator saw JIT objects. A CPU-only environment without the accelerator packages used the repository's standard fixtures and passed the same 1,625 items with no test changes or exclusions (`cpu-only.log`). This includes GDN, Qwen4, warmup and override tests. `bash format.sh ci` passed.

With Triton Ascend 3.6.0.post4, one fresh process per measurement and independent cache directories, first-call wall time including initialization and synchronization was 26,016 → 23,618 ms with empty caches and 1,269 → 1,141 ms after cache restoration (`independent.log`). These single observations do not establish a startup gain. With restored artifacts, profiler medians over 15 runs in `tmp/profiling/state2-restore` were 1316.8 → 6.1 µs for one row, 2818.7 → 7.7 µs for two and 11831.6 → 19.5 µs for eight. This run imported the public gather from the production source and checked results against CPU indexing and zero initialization. The first paired process also paid one-time compiler startup on the baseline alone, so its first-call times are excluded.

### Isolation outcome and same-input model check

Across all nine paired MTP-off runs, P queue and execution times decreased while D TTFT changed by at most 2.8 ms. The multi-run TTFT ranges were disjoint. Mean TTFT fell 11.59%, 6.91% and 15.76% for P1, P2 and P3. Measured uncached work remained 262,128, 2,097,136 and 210,928 tokens. Decode local and external hit counts also matched in every pair (`tmp/benchmark_data/off1/pairs.txt`).

There were three first-token differences in 144 independently scheduled greedy requests and one in the five-request probe. To separate the implementation from schedule-dependent effects, `trace2` mounted an instrumented GDN caller in a private prefill namespace. Both kernels processed exactly the same live inputs before state writeback. The comparison included the five-request probe, full sets P1/2, P2/1 and P3/1 and individual prompts with discrepancies from P1/4 and P2/2. On each PP rank all 6,090 calls matched bit for bit, covering 7,485 initial-state rows and 630 zero rows with a physical stride of 599,040 elements. In aggregate this checked 8,509,194,240 BF16 elements (`tmp/profiling/trace2/state-*.jsonl`). This excludes a gather-value difference on the replay. It does not establish identical generated sequences across separate service runs.

The diagnostic wrapper removed itself on both workers before profiling. In five steps at 16K, 75 gathers took 0.975 and 1.028 ms per rank. At 128K they took 0.797 and 0.950 ms. Median scalar ratios fell to 0.074–0.104. PP0 sparse attention and indexing still took 328.76 and 241.82 ms at 128K (`tmp/profiling/trace2/p`). Neither operator consumes initial-state flags. The pipeline continues to be limited by attention, projections, routing and residual processing. For formal MTP3 validation the diagnostic instances were shut down. The producer saw the original GDN file inode, the same P and D scripts as the baseline, and only the gather diff (`tmp/runtime_logs/target1/`).

### Target deployment recheck plan

At 2027-01-01T04:02:53+08:00, the first eleven `on1` measurements showed larger apparent TTFT improvements than the isolated comparison. The first two E1 runs also showed higher TPOT. The first D2 acceptance rate changed by 26.21 pp despite the same prompt and greedy settings. Recheck all seven cases on a fresh copy of the original inference code after `on1`, keeping the same order, launch procedure, probe and input sets as `on1`. Preserve the first full baseline and report both comparisons. The fresh pair controls for session startup differences between the original staggered launch and the simultaneous launch. Require the prefill result to hold against the fresh control, and check whether the TPOT differences persist beyond the observed variation. Do not credit acceptance changes as an improvement from the gather.

### Single-item result

Each prefill scenario improved in every paired run with disjoint TTFT ranges and gains in both throughputs. The fresh MTP3 control is the closer comparison because both servers started together and the same probe and order were used. Against this control the TTFT reductions were 10.44%, 6.34% and 17.31% for P1, P2 and P3. The larger apparent gains against the original control include substantial baseline variation. Even two runs of the original code differed in three of 144 first tokens. For the fresh control versus candidate, six first tokens differed. The same-input gather check addresses operator correctness directly.

All 336 requests succeeded in each full suite. Both E1 and E2 improved in TTFT, throughput and E2E latency. Relative to the fresh control, their TPOT increased by 3.42% and 3.70%, while acceptance changed by -1.276 and -2.729 pp. E2 used 16,564 draft steps versus 16,121. This accounts for part of the increase. The higher TPOT remains a risk for combined acceptance. D2 acceptance changed by +7.057 pp, so the observed decode gains cannot be assigned to the gather. See `tmp/benchmark_data/on1/table.md`, `table-fresh.md` and `pairs-fresh.txt` for complete MTP3 comparisons.

The paired tables and evidence are in `pass_perf_tasks.md`. Keep the full E1 and E2 windows for the final combination. The decode graph trial in PT-20270101-03 will use the `off1d` and `on1` results as its starting point.

## PT-20270101-02 Draft and verification cost

Started 2027-01-01T01:40:27+08:00. Reviewed through 2027-01-01T05:12:30+08:00. No implementation selected.

D1 and D2 each require 2,032 uncached prompt tokens across all 16 requests. D2 rounds 1 and 2 have draft acceptance rates of 54.22% and 36.11%, with TPOT of 14.3 and 18.1 ms. Each round uses a distinct prompt repeated 16 times. Compare the same prompts across versions and examine verification and proposal cost per iteration alongside acceptance. The prefill producer already uses `mtp_prefill_rows` to run attention and MoE on request tails, while still populating each prompt's draft KV. Any further pruning must preserve this state for decode.

### Verification graph and proposal budget

The two decode traces in `tmp/profiling/trace1/d` cover ten steady iterations after a 50-step delay. Per rank, tasks occupied about 373 ms. Startup gaps of 163 and 751 ms before the first mapping operation are excluded from the per-step budget. MegaMoe occupied 122–128 ms over 430 calls, recurrent GDN 34 ms over 300 calls, and sparse attention about 22 ms. On DP0, 400 target-layer MegaMoe calls consumed 120.5 ms. The three MTP passes together added 30 calls and 7.9 ms. This fused op already handles routing across the fixed two expert ranks. A replacement must retain packed W4A8 weights, scales and EP synchronization. Splitting the fused communication path would add dispatches without eliminating expert work.

The vocabulary projections explain 33.1 of the 50.4 ms spent in MatMulV2 on DP0. Thirty draft projections of eight rows and ten target projections of 32 rows each read a BF16 `[248320, 2048]` weight. The median 776 µs draft time implies roughly 1.31 TB/s of weight traffic alone. Each proposal depends on the previous sampled ID. Skipping these reads via a shortlist would change the proposal distribution and would require independent acceptance and correctness evidence. The target already limits the logits to verified rows. The startup warning about draft attention rebuilding metadata merits examination against the measured device timeline before altering state updates.

### Draft metadata and replay

The generic startup message about rebuilding metadata does not describe steady QSA replay in the Ascend worker. The `target_dependent_ar` speculator classifies this backend as QSA. Its `_multi_step_decode` replays one merged FULL graph and limits per-replay host preparation to GQA and MLA. Both DP ranks logged active graph replay for the target, draft prefill and draft decode. In `tmp/profiling/trace1/metadata.txt`, the two later draft steps per iteration account for 20 slot-mapping through QSA-length intervals on each device. The entire intervals total 1.085 and 1.110 ms over ten iterations. The longest idle gap between consecutive device tasks in these proposals was 3.5 µs. Even removing all of those metadata intervals would save about 0.3% of a typical 38 ms verification cycle. Slot addresses, positions and lengths must advance between drafts. Adding a second metadata update protocol for both QSA and its indexer has little scope to improve this graph. Revisit if the backend falls out of FULL replay or device gaps develop.

### Review after the mixer change

The same measurements in `tmp/profiling/trace3/metadata.txt` gave 0.998 and 1.139 ms for the 20 intervals, with maximum idle gaps of 3.5 and 3.75 µs. MegaMoe remains the largest decode cost. Next to it, the 300 native recurrent calls take 33.5–33.7 ms per rank for ten steps. A typical step already passes the 8 × 4 state index table, raw gates and 32-element parameters to a fused recurrent op after the causal convolution. The BF16 128-wide path fuses Q/K normalization, gate computation and beta sigmoid. Eliminating intermediate speculative states requires a compatible replay and commit mechanism across both PD workers. The existing `validate_qwen_gdn_recoverssm` requires PP1, whereas the producer is PP2. Changing the cache representation and the PP transfer protocol would need joint numerical and rollback coverage. No independent removal of work in this path is supported by the trace. Analysis ended 2027-01-01T06:14:32+08:00.

## PT-20270101-03 HyperConnection dispatch in the decode graph

Started 2027-01-01T02:36:09+08:00. Closed 2027-01-01T07:52:09+08:00. Not retained.

The target graph performs 810 TextGatedResidual calls and 800 combine operations over ten steps. They occupy 40.96 and 4.94 ms on DP0. The 32-row graph uses the stock mixer despite the startup log reporting 81 prepared pairs of FRACTAL_NZ weights (700,448,768 bytes). The compiled backbone contains a direct call to the CANN operator with symbolic row count. The separate MTP graphs do use the decomposed NZ path. The shape guard in `hc_fused.py` is evaluated during tracing and may specialize to the large warmup shape. Compare both existing paths in replay with matched layer weights and check numerical error before considering runtime dispatch.

`tmp/test_results/hc/compare.log` compares CANN plus combine with the existing decomposed path. ACLGraph replay used 32 distinct copies of the BF16 layer-0 MLP mixer, 4 streams of 2,048 features and a 256-column projection with a padded injection gate. Across nine timed groups of six replays the medians were 40.52 → 22.91 µs at 8 rows and 42.15 → 35.31 µs at 32 rows. The 16, 64 and 128 row probes were also faster. In all cases the refreshed residual and injection were equal. Mixed outputs differed by up to 0.003906 between paths and up to 0.007812 against a PyTorch reference with FP32 matmuls and BF16 intermediates. Every element met the repository BF16 limits. Replay and eager results matched within each implementation.

Select D1 and D2 with TPOT and both throughputs as primary metrics. Isolate at MTP-off against the retained prefill implementation, then check MTP3 with paired inputs and draft counters. Only a compiled decode graph with prepared weights and supported layouts is in scope. Preserve the eager, padded, large-row and batch-invariant paths. Reuse the existing projection tensors to avoid a new memory cost. The component result alone is insufficient because rounding differences can change the subsequent token stream and acceptance.

### Isolation and device execution

The A2 implementation defers the row check until ACLGraph warmup or capture by passing both ND and prepared NZ projections to one custom op. Its fake implementation delegates to the existing mixer shape function. It reuses the original ND calculation outside capture, for unequal row counts or beyond 256 rows. There is no new weight copy. The scope excludes batch-invariant mode, final mixers and missing NZ pairs. This leaves eager prefill unchanged.

Under MTP-off the parent executed 81 stock TextGatedResidual ops and 80 combines per target step. The candidate's compiled graph contains 78 new calls, 3 stock mixers and 2 standalone combines per rank. Both ranks ran graph replay. In `tmp/benchmark_data/off2d` versus `off1d`, all three D1 and all three D2 rounds reduced TPOT. Means fell 6.06% and 6.22% respectively, with no overlap of the three-run ranges. Output and total throughput increased by 7.25% and 6.37%. Each pair had 2,032 uncached tokens on P, matched local and external D hits, no draft tokens, and 16 successful 1,024-token responses. See `pairs.txt`, `verified.txt`, and `table.md` under `off2d`.

In the MTP3 trace the graph actually executed 780 five-kernel intermediate mixes per rank over ten steps. Each mix contains a combined residual update and normalization, two MatMulV2 calls, a fused activation and injection, and the gate mix. Including the remaining stock calls, the target mixers occupied 45.901 → 43.080 ms on DP0 and 47.648 → 41.388 ms on DP1. The smaller gain than the isolated 32-row replay reflects higher device times for the five ops within the full model. The trace also shows 430 MegaMoe calls, 300 recurrent GDN calls and 130 sparse attention calls per device, as before. Compare `tmp/profiling/trace3/target-mix.txt` against `trace1`. The timing excludes the drafter and does not treat profiler pauses as model work. These diagnostics used the same warmup, probe seed and 50-step delay, outside formal measurement.

### Numerical checks and limitations

The MTP-off long greedy predictions differ in every request pair. There are only six distinct prompts here, each repeated 16 times. Even within one run, identical inputs can have several continuations. A weight-by-weight check isolates rounding from accumulated generation effects. `tmp/tools/hc_all.py` read the exact 78 checkpoint modules named by the compiled graph. It replayed both paths with the same synthetic BF16 inputs at 8, 32, 80 and 128 rows. Each replay used fresh activations after capture. Compared with the PyTorch reference, the candidate residuals were exact. All 39,616,512 mixed and 77,376 injection values met the repository BF16 tolerance. Maximum absolute errors were 0.015625 and 0.00390625. Against the stock path, 30,612 mixed values and one injection differed within tolerance. This operator check does not establish that the two autoregressive outputs are identical. See `tmp/test_results/hc/all.log`.

The combined CPU suite passed 1,763 tests, including dynamic tracing with large, partial, small and out-of-scope cases. The A2 HC graph and tiling suites passed 31 tests, with six other-device skips. GDN regression checks on A2 passed 47 tests with seven A5-only skips. Logs are `tmp/test_results/hc/{cpu01,npu01,ssm-combination}.log`. `bash format.sh ci` passed after Ruff wrapped one line. Target deployment checks use `tmp/runtime_logs/target2` and `tmp/benchmark_data/on2`, with profiling disabled.

### Additional paired decode runs

The first 16K MTP3 decode sample has lower mean TPOT and lower whole-window output throughput. D2 also showed large acceptance differences between previous launches. Before making a decision, extend D1 and D2 by six independent prompt sets (4–9) per version, generated with the same seed formula and methodology. Retain and report the initial three and the full nine. Compare client completion tails and the same-window draft counters. The additional prompts are fixed before running them. No change to the metric or acceptance criterion is planned. Measure these on the candidate, parent and original inference code. Check that no measured workload changes across versions.

Extend E1 by six matched input sets on the same three versions. E1 is the unresolved mixed-workload risk identified after PT-20270101-01. In the first two combination samples its TPOT moved differently from the draft acceptance rate. E2 already recovered relative to the parent in both throughput and TPOT, so retain the original three E2 runs for now. In all extensions, start each service pair afresh, run the same smoke and functional checks and interleave D1, D2 and E1 for each input set.

### Decision after nine paired runs

The full MTP3 suite and the six additional D1/D2/E1 sets succeeded on the candidate, the parent and the original inference code. The first D1 pair illustrates the influence of stragglers. Mean request latency fell from 14.754 to 13.875 s while the longest grew from 15.011 to 17.034 s. Over nine matched sets the candidate lost 2.87% of D1 and 7.12% of D2 service throughput relative to the parent. Seven D2 windows were slower. D1 TPOT increased 5.31% as the draft acceptance rate fell 5.428 pp. There was substantial variation by input. In an exploratory paired resampling of nine sets the 95% ranges for the change in output throughput were -14.01% to +11.11% for D1 and -16.55% to +6.63% for D2. This does not establish a population-level slowdown, but the target deployment has no reliable benefit and shows a repeated tail risk. The small change in median inter-token latency (-0.69% and -0.36%) is insufficient to compensate. The implementation was removed. See `unpass_perf_tasks.md` and `tmp/benchmark_data/nine-on2/spread-parent.txt`.

## PT-20270101-04 Large prefill residuals and sparse attention

Started 2027-01-01T02:41:09+08:00. Ended 2027-01-01T05:12:30+08:00. Analysis only.

At 128K, PP0 spent about 229 ms on residual writeback and TextGatedResidual over five steps. The median vector read ratio in `_hc_combine_final_rowpair_kernel` was 0.824. The existing three-kernel implementation in `hc_prefill.py` only selects A3 and A5. Probe reuse on A2 with a representative padded down projection, comparing both output correctness and full-path device time. A separate combine-only measurement distinguishes any improvement in writes from the cost of reimplementing the mixer. The indexer's median vector compute ratio was 0.947 at 128K. Reusing selected blocks across queries would change the attention computation. Inspect the existing Union batching and how selected blocks are consumed before considering additional work there.

The full large-row fusion did not justify enabling another device. At 8,192 rows the eager wrapper took 1,333 µs with stock CANN and 1,516 or 2,234 µs with the two existing Triton strategies (`tmp/test_results/hc/prefill.log`). At 4,096 rows the cached version took 788 versus 877 µs. Device-only traces of 25 alternating launches per kernel (`tmp/profiling/combine1`) resolved an apparent combine-only gain in wall time. At 8,192 rows the median device costs were 378.8 µs for the existing row pair and 380.1 µs for the single-row variant. At 4,096 rows these were 182.3 and 104.8 µs. The model traces had 7,168, 8,064 and 8,073 rows in the backbone. A path specialized to half batches would miss the dominant work. No change to prefill HC is planned.

For long prompts, `qsa.py` forwards the indexer's selected blocks directly to Union. `lightning_indexer.py` already bypasses packing in this case. `attention_dispatch.py` groups adjacent prefill requests, prepares invariant lengths and tables once per step and returns a single full batch directly. The five PP0 steps at 128K issued 25 indexers and 25 GBSA calls, one pair per full layer per step. Union counts are layer dependent. Sharing them across layers or pruning selected blocks would alter the attention input. Another wrapper would still incur both expensive operations, while revising the INT8 indexer or Union implementation requires the underlying CANN kernel source. Retain the existing path.

## PT-20270101-05 Small-batch HyperConnection graph dispatch

Started 2027-01-01T07:53:12+08:00. Closed 2027-01-01T09:32:19+08:00. Not retained. Parent `97549b567ab53c2405cd871d738d503067dedfe1` retains only PT-20270101-01.

PT-20270101-03 measured 40.52 → 22.91 µs at 8 rows and 40.26 → 26.35 µs at 16 rows. At 32 rows the full graph saved less than 1 ms per target step and changed the MTP continuations throughout the main verification loop. Use the same compiled A2 dispatch mechanism only up to 16 local rows. This is the largest measured size with over 10 µs saved per mixer, and a full four-request MTP3 verification group fits in those rows. Keep the stock computation for the steady eight-request verification workload per rank. This also limits changes to the logits on larger graphs. A threshold on the actual matrix shape avoids gating by serving parameters or benchmark identity.

D1 and D2 TPOT, output throughput and total throughput remain primary. Recheck isolation with MTP off and the same three sets, then run all seven MTP3 scenarios with nine paired sets for D1, D2 and E1 and three for all others. Check the mixed-load risks in E1 and E2, and verify actual dispatch both below and above the threshold. The earlier MTP-off parent code matches the current parent. The existing paired MTP3 controls are also unchanged. Any new implementation must independently pass the target deployment checks.

### Implementation and checks

The A2 capability permits a Dynamo-only dispatch for configured BF16 intermediate mixers with both NZ projections prepared. The custom op preserves the existing fake tensor shape contract, checks concrete row counts during graph capture and uses the original combine and vendor op above 16 rows, with incomplete rows, or outside capture and warmup. The existing draft-model policy remains intact. The code adds no weight copy. The 78 intermediate nodes per rank are in the compiled backbone. The separately profiled eight-request probe in `tmp/profiling/trace4/` ran 780 decomposed target mixes per rank across ten 16-row verification steps. The median device times of the five operations summed per mix were 43.11 and 42.01 µs. Each rank retained 30 vendor calls. This probe demonstrates execution only. It has fewer requests than the earlier 32-row probe and is not used for a speed comparison.

The 1,763 CPU tests passed. On A2, 32 HC tests passed, five tests required A3 or A5 prefill support and one had an empty parameter set. The GDN implementation and its tests are unchanged from the 47-pass A2 recheck. `tmp/tools/hc_small.py` replayed fresh activations through both paths with the 78 checkpoint modules. At 1, 4, 8, 12 and 16 rows, all 6,549,504 mixed values were within BF16 tolerance of the PyTorch reference with a maximum error of 0.0078125. Residuals and all 12,792 gate values were exact. The new and stock mixed tensors differed at 4,448 elements. At 17 and 32 rows all three outputs were bitwise equal between paths. Results are in `tmp/test_results/small/`, `tmp/test_results/hc/small-unit.log` and `tmp/runtime_logs/format-hc05.log`.

The MTP-off comparison `off1d` → `off3d` completed all 96 requests per version with matching work. Every pair improved in TPOT and both throughputs. D1 and D2 mean TPOT fell 5.38% and 5.83% with disjoint three-run ranges. Output throughput rose 6.39% and 5.87%. The formal and profiling launches used identical inference diffs, archived separately from the profiling settings. MTP3 checks use `on3` and `more-small`.

### Decision and remaining risks

The small-row restriction did preserve more of the 16K continuations. The steady 32-row mixer was bitwise identical in direct tests, but an entire request need not stay in a 32-row graph. The D2 first three MTP3 measurements showed lower throughput. The extended comparison against the parent confirmed an 8.11% drop in the nine-set mean. Six pairs lost throughput. A 16,000-draw paired bootstrap on sets (seed 20270101) gave a descriptive 95% interval of -13.53% to -2.66%. This result rules out retaining the change even though the E2 comparison improved. See `tmp/benchmark_data/nine-on3/spread-parent.txt` and `unpass_perf_tasks.md`. Reverted the code and confirmed the previous inference tree. Do not keep adjusting cutoffs. A retry would need evidence for a mixer that preserves the exact vendor rounding or an independent way to address the completion tail.

### Final validation plan for PT-20270101-01

After removal of the two decoder candidates, PT-20270101-01 is the only retained implementation. Repeat the target MTP3 suite on the restored version, including all seven fixed scenarios. Keep the existing matching original-code controls, retain the previous paired data and add six E2 sets per version using the same generation and length checks. E2 TPOT rose in all three previous pairs against the fresh control. The extra independent sets will check whether this persists. D1, D2 and E1 already have six additional matched sets for both original and retained inference versions. All paired data, including slow windows, count in the assessment. No service tuning or change of prefix policy is involved.
