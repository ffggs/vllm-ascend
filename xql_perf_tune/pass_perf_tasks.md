# Qwen4-35B-A3B performance results

## PT-20270101-01 Prefill initial-state gather

Started 2027-01-01T01:51:44+08:00. Single-item validation completed 2027-01-01T05:04:12+08:00.

Implementation `0344d8ffedc1ac6169877a346a2886502c6f0af9`. The parent `aa6bcd9de84f003d364aaaf9f5ad72a80a649e9c` has the same inference code as `51133d998eea2dbfb16d14cadbcc75c7df652dd5`.

### Scope and evidence

The measured eager prefill path gathers one BF16 state per active row on 15 GDN layers per pipeline rank. Combining a row predicate and an element mask generated slow scalar reads. Each tile now takes a uniform branch. Only the continuation path reads a physical row ID and a vector of states. Fresh rows write zeros. Both stores keep the existing tail mask, grid, dtype and stride contract. No persistent workspace was added.

The primary metric is TTFT on P1, P2 and P3 with both service throughputs protected. The protocol, runtime versions, allowed hit rates and fixed inputs are in `perf_analyze.md`. Each service version in the three comparisons below completed all 144 prefill requests and passed the length, concurrency, cache and timing checks. Each candidate comparison uses the same input sets, P uncached counts and D cache splits. Single-token outputs have no TPOT. When enabled, MTP proposed three tokens per request, with no accepted tokens for these one-token outputs. When disabled, draft counters were absent.

### MTP disabled, paired isolation

| Scenario | TTFT (ms) | TPOT (ms/token) | Output (tokens/s) | Total (tokens/s) | E2E (ms) | Draft acceptance | Measured prefix hits | Runs and ranges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Prefill 16K/1, pc 0%, c16 | 6756.4 → 5973.5 (-11.59%) | N/A | 1.3954 → 1.5728 (+12.71%) | 22864.6 → 25769.9 (+12.71%) | 6756.8 → 5974.0 (-11.59%) | N/A | 0.0000% → 0.0000% (+0.000 pp) | 3 runs, TTFT 6646.3–6968.4 → 5962.0–5986.2 |
| Prefill 128K/1, pc 0%, c16 | 49733.0 → 46297.6 (-6.91%) | N/A | 0.1743 → 0.1864 (+6.96%) | 22845.5 → 24437.1 (+6.97%) | 49733.8 → 46298.0 (-6.91%) | N/A | 0.0000% → 0.0000% (+0.000 pp) | 3 runs, TTFT 49114.8–50816.5 → 46207.8–46445.7 |
| Prefill 128K/1, pc 90%, c16 | 8126.9 → 6846.5 (-15.76%) | N/A | 1.2511 → 1.4713 (+17.60%) | 163984.5 → 192847.6 (+17.60%) | 8127.4 → 6847.0 (-15.75%) | N/A | 89.9421% → 89.9421% (+0.000 pp) | 3 runs, TTFT 7965.6–8330.3 → 6722.2–6941.2 |

### MTP3, original target baseline

| Scenario | TTFT (ms) | TPOT (ms/token) | Output (tokens/s) | Total (tokens/s) | E2E (ms) | Draft acceptance | Measured prefix hits | Runs and ranges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Prefill 16K/1, pc 0%, c16 | 8360.7 → 6155.8 (-26.37%) | N/A | 1.1086 → 1.5230 (+37.38%) | 18164.2 → 24955.1 (+37.39%) | 8361.2 → 6156.2 (-26.37%) | 0.00% → 0.00% (+0.000 pp) | 0.0000% → 0.0000% (+0.000 pp) | 3 runs, TTFT 7986.9–8565.6 → 6131.8–6198.6 |
| Prefill 128K/1, pc 0%, c16 | 57073.0 → 47151.6 (-17.38%) | N/A | 0.1518 → 0.1829 (+20.49%) | 19892.1 → 23970.1 (+20.50%) | 57073.4 → 47152.1 (-17.38%) | 0.00% → 0.00% (+0.000 pp) | 0.0000% → 0.0000% (+0.000 pp) | 3 runs, TTFT 54642.3–58604.2 → 47086.0–47237.9 |
| Prefill 128K/1, pc 90%, c16 | 10793.7 → 7124.7 (-33.99%) | N/A | 0.9258 → 1.4054 (+51.81%) | 121347.2 → 184216.5 (+51.81%) | 10794.1 → 7125.2 (-33.99%) | 0.00% → 0.00% (+0.000 pp) | 89.9421% → 89.9421% (+0.000 pp) | 3 runs, TTFT 9651.1–11491.9 → 6987.4–7219.6 |

### MTP3, fresh baseline with the same launch order

| Scenario | TTFT (ms) | TPOT (ms/token) | Output (tokens/s) | Total (tokens/s) | E2E (ms) | Draft acceptance | Measured prefix hits | Runs and ranges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Prefill 16K/1, pc 0%, c16 | 6873.5 → 6155.8 (-10.44%) | N/A | 1.3614 → 1.5230 (+11.87%) | 22306.6 → 24955.1 (+11.87%) | 6874.0 → 6156.2 (-10.44%) | 0.00% → 0.00% (+0.000 pp) | 0.0000% → 0.0000% (+0.000 pp) | 3 runs, TTFT 6843.4–6925.2 → 6131.8–6198.6 |
| Prefill 128K/1, pc 0%, c16 | 50344.6 → 47151.6 (-6.34%) | N/A | 0.1714 → 0.1829 (+6.67%) | 22470.4 → 23970.1 (+6.67%) | 50345.2 → 47152.1 (-6.34%) | 0.00% → 0.00% (+0.000 pp) | 0.0000% → 0.0000% (+0.000 pp) | 3 runs, TTFT 50262.7–50463.5 → 47086.0–47237.9 |
| Prefill 128K/1, pc 90%, c16 | 8615.7 → 7124.7 (-17.31%) | N/A | 1.1778 → 1.4054 (+19.32%) | 154386.9 → 184216.5 (+19.32%) | 8616.1 → 7125.2 (-17.30%) | 0.00% → 0.00% (+0.000 pp) | 89.9421% → 89.9421% (+0.000 pp) | 3 runs, TTFT 8257.9–9071.1 → 6987.4–7219.6 |

### Interpretation and checks

Each prefill scenario improved in every paired run with disjoint TTFT ranges and gains in both throughputs. The fresh MTP3 control is the closer comparison because both servers started together and the same probe and order were used. Against this control the TTFT reductions were 10.44%, 6.34% and 17.31% for P1, P2 and P3. The larger apparent gains against the original control include substantial baseline variation. Even two runs of the original code differed in three of 144 first tokens. For the fresh control versus candidate, six first tokens differed. The same-input gather check addresses operator correctness directly.

All 336 requests succeeded in each full suite. Both E1 and E2 improved in TTFT, throughput and E2E latency. Relative to the fresh control, their TPOT increased by 3.42% and 3.70%, while acceptance changed by -1.276 and -2.729 pp. E2 used 16,564 draft steps versus 16,121. This accounts for part of the increase. The higher TPOT remains a risk for combined acceptance. D2 acceptance changed by +7.057 pp, so the observed decode gains cannot be assigned to the gather. See `tmp/benchmark_data/on1/table.md`, `table-fresh.md` and `pairs-fresh.txt` for complete MTP3 comparisons.

In the separate `trace2` model run both ranks compared the parent and candidate on identical live pages. All 12,180 calls were byte-identical. The wrapper removed itself before profiling. Across five 16K steps, per-rank cumulative gather time fell from 173.73 and 168.58 ms to 0.975 and 1.028 ms. Across five 128K steps it fell from 89.77 and 90.20 ms to 0.797 and 0.950 ms. Formal measurements used separate uninstrumented service processes.

The CPU suite passed 1,625 tests. The Ascend 910B3 suite passed 47, with seven A5-only tests skipped by hardware checks. Fresh and cached rows, padded and overlapping layouts, partial tiles, strided metadata, explicit dtype conversions, checkpoint restore and cache preservation were covered. Only the A2 hardware was available. See `tmp/test_results/ssm/`, `tmp/profiling/trace1/`, `tmp/profiling/trace2/`, `tmp/benchmark_data/{off0,off1,base,base2,on1}/` and `tmp/runtime_logs/{isolate0,isolate1,boot5,control1,target1}/`. The kernel does not change recurrent decode. End-to-end TPOT, MTP acceptance and GPQA are evaluated separately from this prefill decision.

## Combined validation of Qwen4-35B-A3B on 2027-01-01

The final recheck ran from 2027-01-01T09:34:09+08:00 to 2027-01-01T10:54:32+08:00. The original baseline is `51133d998eea2dbfb16d14cadbcc75c7df652dd5`. The only retained implementation is PT-20270101-01 at `0344d8ffedc1ac6169877a346a2886502c6f0af9`. The recheck used `f3e452a12298a59f08cc4461b3e056f04431a164`, whose inference and test trees match that implementation. No decoder experiment remains. The P and D scripts match the previous target deployment. MTP3 target and draft graphs replayed on both decode ranks.

### All paired MTP3 measurements

| Scenario | TTFT (ms) | TPOT (ms/token) | Output (tokens/s) | Total (tokens/s) | E2E (ms) | Draft acceptance | Measured prefix hits | Runs and ranges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Prefill 16K/1, pc 0%, c16 | 7617.1 → 6156.9 (-19.17%) | N/A | 1.2350 → 1.5231 (+23.33%) | 20235.4 → 24955.6 (+23.33%) | 7617.6 → 6157.4 (-19.17%) | 0.00% → 0.00% (+0.000 pp) | 0.0000% → 0.0000% (+0.000 pp) | 6 runs, TTFT 6843.4–8565.6 → 6128.8–6200.0 |
| Prefill 128K/1, pc 0%, c16 | 53708.8 → 47149.8 (-12.21%) | N/A | 0.1616 → 0.1828 (+13.13%) | 21181.3 → 23965.0 (+13.14%) | 53709.3 → 47150.3 (-12.21%) | 0.00% → 0.00% (+0.000 pp) | 0.0000% → 0.0000% (+0.000 pp) | 6 runs, TTFT 50262.7–58604.2 → 47079.7–47245.6 |
| Prefill 128K/1, pc 90%, c16 | 9704.7 → 7133.8 (-26.49%) | N/A | 1.0518 → 1.4024 (+33.33%) | 137867.0 → 183820.4 (+33.33%) | 9705.1 → 7134.2 (-26.49%) | 0.00% → 0.00% (+0.000 pp) | 89.9421% → 89.9421% (+0.000 pp) | 6 runs, TTFT 8257.9–11491.9 → 6987.4–7233.9 |
| Decode 16K/1K, pc 100%, c16 | 1707.7 → 1325.7 (-22.37%) | 11.53 → 11.62 (+0.72%) | 1128.2898 → 1119.0188 (-0.82%) | 19180.9 → 19023.3 (-0.82%) | 13510.7 → 13218.8 (-2.16%) | 74.98% → 73.56% (-1.417 pp) | 99.2248% → 99.2248% (+0.000 pp) | 12 runs, TTFT 1414.9–2237.9 → 1288.4–1384.5, TPOT 10.30–13.40 → 10.30–13.20, output 1017.98–1243.11 → 746.20–1257.98 |
| Decode 128K/1K, pc 100%, c16 | 2284.2 → 1817.7 (-20.42%) | 13.83 → 13.38 (-3.25%) | 905.8258 → 938.6820 (+3.63%) | 116851.5 → 121090.0 (+3.63%) | 16419.3 → 15502.5 (-5.58%) | 63.87% → 67.77% (+3.906 pp) | 99.9031% → 99.9031% (+0.000 pp) | 12 runs, TTFT 1945.7–2872.2 → 1750.3–1934.0, TPOT 11.70–18.50 → 11.60–18.30, output 604.13–1123.30 → 628.85–1116.47 |
| End-to-end 16K/1K, pc 0%, c16 | 7943.6 → 6209.2 (-21.83%) | 11.65 → 11.98 (+2.86%) | 627.6622 → 677.4901 (+7.94%) | 10670.3 → 11517.3 (+7.94%) | 19861.4 → 18461.6 (-7.05%) | 66.47% → 65.99% (-0.477 pp) | 0.0000% → 0.0000% (+0.000 pp) | 12 runs, TTFT 6923.7–9341.9 → 6185.3–6225.8, TPOT 11.10–12.20 → 11.00–12.60, output 482.18–723.47 → 562.25–722.20 |
| End-to-end 128K/1K, pc 50%, c16 | 30507.4 → 25608.9 (-16.06%) | 9.73 → 9.86 (+1.28%) | 257.5536 → 294.2838 (+14.26%) | 33224.4 → 37962.6 (+14.26%) | 40473.8 → 35692.1 (-11.81%) | 69.30% → 69.63% (+0.330 pp) | 49.9027% → 49.9027% (+0.000 pp) | 12 runs, TTFT 27853.3–34820.3 → 25444.5–25790.3, TPOT 9.00–10.40 → 9.40–10.50, output 225.48–277.49 → 283.21–299.11 |

All 1,056 measured requests per version succeeded. Both versions used the same prompts, input and output counts, peak concurrency 16, measured prefix fractions and uncached work in every pair. Output and total throughput refer to the same whole-service window. The AISBench TPOT placeholder for one generated token is excluded. The acceptance rate for those requests is zero because the counters include three proposed and zero accepted tokens per request.

Each version contributed two complete 21-run suites over the original three sets and a further six matched sets for each D and E case. The six prefill measurements use three distinct prompt sets. Each 12-run decode or mixed case uses nine distinct prompt sets. The same first three sets were replayed after full restarts. All runs count equally within a scenario. Pairing was `base` → `on1`, `base2` → `final`, `more-base` → `more-parent` and `more-e2-base` → `more-e2-final`. See `tmp/benchmark_data/all-retained/` and `tmp/tools/composite.py`. Timing and acceptance varied even on unchanged code. In particular the large prefill gains against the first control include slower baseline runs. The closer control below has the same simultaneous P/D launch, probe, order and warmups as the restored candidate.

### Final restart against the matched fresh baseline, MTP3

| Scenario | TTFT (ms) | TPOT (ms/token) | Output (tokens/s) | Total (tokens/s) | E2E (ms) | Draft acceptance | Measured prefix hits | Runs and ranges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Prefill 16K/1, pc 0%, c16 | 6873.5 → 6158.0 (-10.41%) | N/A | 1.3614 → 1.5231 (+11.88%) | 22306.6 → 24956.1 (+11.88%) | 6874.0 → 6158.5 (-10.41%) | 0.00% → 0.00% (+0.000 pp) | 0.0000% → 0.0000% (+0.000 pp) | 3 runs, TTFT 6843.4–6925.2 → 6128.8–6200.0 |
| Prefill 128K/1, pc 0%, c16 | 50344.6 → 47148.0 (-6.35%) | N/A | 0.1714 → 0.1828 (+6.61%) | 22470.4 → 23960.0 (+6.63%) | 50345.2 → 47148.5 (-6.35%) | 0.00% → 0.00% (+0.000 pp) | 0.0000% → 0.0000% (+0.000 pp) | 3 runs, TTFT 50262.7–50463.5 → 47079.7–47245.6 |
| Prefill 128K/1, pc 90%, c16 | 8615.7 → 7142.8 (-17.10%) | N/A | 1.1778 → 1.3994 (+18.81%) | 154386.9 → 183424.2 (+18.81%) | 8616.1 → 7143.3 (-17.09%) | 0.00% → 0.00% (+0.000 pp) | 89.9421% → 89.9421% (+0.000 pp) | 3 runs, TTFT 8257.9–9071.1 → 7033.1–7233.9 |
| Decode 16K/1K, pc 100%, c16 | 1498.0 → 1336.6 (-10.78%) | 12.03 → 11.97 (-0.55%) | 1110.6672 → 1139.4834 (+2.59%) | 18881.3 → 19371.2 (+2.59%) | 13812.3 → 13611.8 (-1.45%) | 70.87% → 71.18% (+0.307 pp) | 99.2248% → 99.2248% (+0.000 pp) | 3 runs, TTFT 1414.9–1631.5 → 1308.4–1372.4, TPOT 10.40–13.40 → 10.40–13.20, output 1060.36–1170.64 → 1086.21–1230.94 |
| Decode 128K/1K, pc 100%, c16 | 1979.8 → 1846.5 (-6.73%) | 14.77 → 14.00 (-5.19%) | 847.5717 → 859.8392 (+1.45%) | 109336.7 → 110919.3 (+1.45%) | 17048.9 → 16159.9 (-5.21%) | 58.11% → 64.59% (+6.479 pp) | 99.9031% → 99.9031% (+0.000 pp) | 3 runs, TTFT 1947.6–2007.8 → 1811.1–1908.0, TPOT 11.80–18.50 → 11.80–18.30, output 623.94–1123.30 → 628.85–1116.47 |
| End-to-end 16K/1K, pc 0%, c16 | 7737.1 → 6214.3 (-19.68%) | 11.70 → 12.37 (+5.70%) | 632.8022 → 657.7268 (+3.94%) | 10757.6 → 11181.4 (+3.94%) | 19709.3 → 18871.9 (-4.25%) | 66.30% → 63.01% (-3.294 pp) | 0.0000% → 0.0000% (+0.000 pp) | 3 runs, TTFT 6923.7–9341.9 → 6200.6–6224.2, TPOT 11.20–12.20 → 12.20–12.60, output 589.27–683.41 → 562.25–706.28 |
| End-to-end 128K/1K, pc 50%, c16 | 28124.8 → 25661.6 (-8.76%) | 9.90 → 9.73 (-1.68%) | 271.0969 → 293.4931 (+8.26%) | 34971.5 → 37860.6 (+8.26%) | 38246.9 → 35624.0 (-6.86%) | 68.47% → 70.70% (+2.227 pp) | 49.9027% → 49.9027% (+0.000 pp) | 3 runs, TTFT 27853.3–28400.2 → 25561.3–25734.1, TPOT 9.60–10.20 → 9.40–10.10, output 262.60–277.22 → 288.13–298.12 |

For the comparison with the original launch, see `tmp/benchmark_data/final/table.md`. For the six extra E2 sets alone, see `tmp/benchmark_data/more-e2-final/table.md`. Those sets showed TTFT -15.00%, output and total throughput +12.99% and TPOT +0.34%. The initial three-set E2 TPOT increase did not persist across the full comparison.

### Correctness and caveats

The final CPU regression suite passed all 1,625 tests. The A2 NPU suite passed 47 tests with seven automatic skips for A5-only CHUNK32 coverage. Logs are `tmp/test_results/ssm/final-cpu.log` and `final-npu.log`. The gather had already matched the previous kernel byte for byte on 12,180 paired in-model calls over 8,509,194,240 BF16 elements. Both servers completed the functional checks, and the final decode graph has the original 81 stock TextGatedResidual and 80 combine calls. See `tmp/runtime_logs/target-final/` and `tmp/profiling/trace2/equal.txt`.

D1 output throughput was lower by 0.82% across all pairs. Eleven windows improved and one fell 36.93%, with a 13.80 pp drop in draft acceptance in that window. All measurements were retained. D2 acceptance rose 3.906 pp. The isolated gather is outside recurrent decode, so neither movement is evidence of a direct decoder speedup.

E1 exposes a tradeoff. Mean TPOT increased from 11.65 to 11.98 ms/token (+2.86%), while TTFT fell 21.83%, both throughputs rose 7.94% and E2E fell 7.05%. The fresh three-set comparison alone shows +5.70% TPOT. Across 12 pairs, TPOT increased in eight, tied in two and fell in two. The corresponding 95% paired bootstrap interval was +0.50% to +5.20%. This is a descriptive check on measurement windows with repeated input sets. It does not account for every source of deployment variance. The E1 TPOT increase must be considered separately from the prefill wins.

### Accuracy setup and acceptance status

At 2027-01-01T11:13:23+08:00 overall acceptance was pending the decision on E1 TPOT. No formal accuracy round had completed. In a separate preflight, AISBench with `--dry-run` and debug execution sent real requests. Its log records one warmup followed by 107 submissions and 67 responses before termination. The client was stopped and both queues drained. The partial files in `tmp/test_results/accuracy/preflight/` are excluded from scoring and cannot be reused as predictions.

The native `gpqa_gen_0_shot_cot_chat_prompt` configuration loads 198 distinct items from `gpqa_diamond.csv`. Its sequential placeholder substitution differs from a single Python format operation on three items containing braces. The preflight used the native dataset reader and template to regenerate all 198 prompt hashes and obtain lengths from the service tokenizer with `enable_thinking=True` and `reasoning_effort=xhigh`. The longest input remains 2,812 tokens. The maximum budget of 133,887 tokens includes 131,072 generation tokens and three draft positions. This requires 117 blocks of 1,152 tokens. Each decode rank supports 20 sequences under both the effective token capacity and the block limit, below the configured limit of 32. Prefill supports 49. The resulting client concurrency is 40. The evaluation command disables AISBench's extra warmup with `--num-warmups 0` and leaves sampling parameters to the model. See `tmp/test_results/accuracy/budget.json` and `tmp/test_results/accuracy/preflight/prompt-lengths.json`.
