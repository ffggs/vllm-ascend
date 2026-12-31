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
