# Qwen4-35B-A3B experiments excluded from delivery

## PT-20270101-03 HyperConnection dispatch through 256 rows

Started 2027-01-01T02:36:09+08:00. Closed 2027-01-01T07:52:09+08:00. Parent `453615f729a19d4ceddcf242ebca7b0a569d2490` includes PT-20270101-01. The environment, workload and cache tolerances are in `perf_analyze.md`.

A large trace batch had prevented the compiled backbone from using the existing prepared NZ projections. The candidate deferred dispatch to graph capture on A2, reused the intermediate BF16 mixers through 256 rows and kept the stock fallback. This reduced standalone mixer cost. In ten MTP3 steps on each DP rank, 780 of the original 810 stock TextGatedResidual calls used the new path. D1 and D2 TPOT and both throughputs were the primary metrics.

### MTP disabled, isolation

| Scenario | TTFT (ms) | TPOT (ms/token) | Output (tokens/s) | Total (tokens/s) | E2E (ms) | Draft acceptance | Measured prefix hits | Runs and ranges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Decode 16K/1K, pc 100%, c16 | 1316.1 → 1255.4 (-4.61%) | 24.77 → 23.27 (-6.06%) | 606.1571 → 650.0906 (+7.25%) | 10304.7 → 11051.5 (+7.25%) | 26658.9 → 25041.0 (-6.07%) | N/A | 99.2248% → 99.2248% (+0.000 pp) | 3 runs, TTFT 1307.2–1327.3 → 1234.3–1295.8, TPOT 24.70–24.80 → 23.20–23.30, output 596.59–612.16 → 648.65–651.43 |
| Decode 128K/1K, pc 100%, c16 | 1777.0 → 1736.0 (-2.31%) | 25.73 → 24.13 (-6.22%) | 577.3058 → 614.0616 (+6.37%) | 74472.5 → 79214.0 (+6.37%) | 28066.4 → 26416.1 (-5.88%) | N/A | 99.9031% → 99.9031% (+0.000 pp) | 3 runs, TTFT 1763.2–1800.9 → 1727.1–1743.7, TPOT 25.60–25.90 → 23.80–24.40, output 574.71–580.98 → 608.91–622.79 |

### MTP3, first full regression against the parent

| Scenario | TTFT (ms) | TPOT (ms/token) | Output (tokens/s) | Total (tokens/s) | E2E (ms) | Draft acceptance | Measured prefix hits | Runs and ranges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Prefill 16K/1, pc 0%, c16 | 6155.8 → 6143.4 (-0.20%) | N/A | 1.5230 → 1.5258 (+0.18%) | 24955.1 → 25000.9 (+0.18%) | 6156.2 → 6143.9 (-0.20%) | 0.00% → 0.00% (+0.000 pp) | 0.0000% → 0.0000% (+0.000 pp) | 3 runs, TTFT 6131.8–6198.6 → 6119.6–6189.7 |
| Prefill 128K/1, pc 0%, c16 | 47151.6 → 47178.7 (+0.06%) | N/A | 0.1829 → 0.1828 (-0.05%) | 23970.1 → 23955.2 (-0.06%) | 47152.1 → 47179.2 (+0.06%) | 0.00% → 0.00% (+0.000 pp) | 0.0000% → 0.0000% (+0.000 pp) | 3 runs, TTFT 47086.0–47237.9 → 47108.9–47282.1 |
| Prefill 128K/1, pc 90%, c16 | 7124.7 → 7127.9 (+0.05%) | N/A | 1.4054 → 1.4037 (-0.12%) | 184216.5 → 183987.3 (-0.12%) | 7125.2 → 7128.4 (+0.05%) | 0.00% → 0.00% (+0.000 pp) | 89.9421% → 89.9421% (+0.000 pp) | 3 runs, TTFT 6987.4–7219.6 → 7037.8–7174.0 |
| Decode 16K/1K, pc 100%, c16 | 1334.9 → 1317.0 (-1.34%) | 11.97 → 11.80 (-1.39%) | 1140.5120 → 1077.6915 (-5.51%) | 19388.7 → 18320.8 (-5.51%) | 13546.4 → 13401.3 (-1.07%) | 71.57% → 71.18% (-0.392 pp) | 99.2248% → 99.2248% (+0.000 pp) | 3 runs, TTFT 1321.8–1360.5 → 1292.0–1355.5, TPOT 10.50–13.10 → 10.30–12.90, output 1089.73–1227.16 → 961.49–1230.01 |
| Decode 128K/1K, pc 100%, c16 | 1870.1 → 1791.5 (-4.20%) | 13.93 → 12.93 (-7.18%) | 873.1472 → 930.7620 (+6.60%) | 112636.0 → 120068.3 (+6.60%) | 16118.9 → 15030.2 (-6.75%) | 65.16% → 68.64% (+3.477 pp) | 99.9031% → 99.9031% (+0.000 pp) | 3 runs, TTFT 1829.3–1934.0 → 1780.6–1807.7, TPOT 11.60–18.20 → 12.60–13.20, output 629.43–1001.44 → 860.21–996.15 |
| End-to-end 16K/1K, pc 0%, c16 | 6219.5 → 6206.4 (-0.21%) | 12.10 → 11.80 (-2.48%) | 663.9859 → 690.4881 (+3.99%) | 11287.8 → 11738.3 (+3.99%) | 18580.4 → 18286.0 (-1.58%) | 65.03% → 66.54% (+1.514 pp) | 0.0000% → 0.0000% (+0.000 pp) | 3 runs, TTFT 6212.0–6225.7 → 6192.8–6215.3, TPOT 11.90–12.40 → 11.30–12.30, output 604.94–693.91 → 652.25–714.29 |
| End-to-end 128K/1K, pc 50%, c16 | 25677.8 → 25647.8 (-0.12%) | 10.27 → 9.60 (-6.49%) | 290.0803 → 296.7861 (+2.31%) | 37420.4 → 38285.4 (+2.31%) | 36168.5 → 35457.8 (-1.96%) | 65.75% → 67.23% (+1.481 pp) | 49.9027% → 49.9027% (+0.000 pp) | 3 runs, TTFT 25561.7–25790.3 → 25582.4–25717.2, TPOT 10.00–10.50 → 9.30–9.80, output 283.21–294.98 → 294.06–300.51 |

### MTP3, all nine paired input sets for the extended cases

| Scenario | TTFT (ms) | TPOT (ms/token) | Output (tokens/s) | Total (tokens/s) | E2E (ms) | Draft acceptance | Measured prefix hits | Runs and ranges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Decode 16K/1K, pc 100%, c16 | 1322.0 → 1316.8 (-0.39%) | 11.50 → 12.11 (+5.31%) | 1112.1973 → 1080.3238 (-2.87%) | 18907.4 → 18365.5 (-2.87%) | 13087.8 → 13713.4 (+4.78%) | 74.36% → 68.93% (-5.428 pp) | 99.2248% → 99.2248% (+0.000 pp) | 9 runs, TTFT 1288.4–1384.5 → 1275.5–1413.5, TPOT 10.30–13.10 → 10.30–15.50, output 746.20–1257.98 → 882.63–1230.01 |
| Decode 128K/1K, pc 100%, c16 | 1808.1 → 1774.1 (-1.88%) | 13.18 → 13.09 (-0.67%) | 964.9630 → 896.3056 (-7.12%) | 124480.2 → 115623.4 (-7.12%) | 15283.3 → 15172.4 (-0.73%) | 68.84% → 67.22% (-1.614 pp) | 99.9031% → 99.9031% (+0.000 pp) | 9 runs, TTFT 1750.3–1934.0 → 1738.6–1830.1, TPOT 11.60–18.20 → 12.60–13.80, output 629.43–1113.65 → 710.32–996.15 |
| End-to-end 16K/1K, pc 0%, c16 | 6207.5 → 6185.3 (-0.36%) | 11.86 → 12.03 (+1.50%) | 684.0779 → 681.5744 (-0.37%) | 11629.3 → 11586.8 (-0.37%) | 18324.8 → 18496.9 (+0.94%) | 66.99% → 65.18% (-1.804 pp) | 0.0000% → 0.0000% (+0.000 pp) | 9 runs, TTFT 6185.3–6225.8 → 5983.9–6237.2, TPOT 11.00–12.40 → 11.30–13.10, output 604.94–722.20 → 623.45–716.02 |

Each version completed 96 measured requests with MTP disabled and 624 with MTP3. The nine-run table includes the first three. Prompt hashes, lengths, concurrency, timing windows and uncached counts matched the protocol. Evidence is under `tmp/benchmark_data/{off1d,off2d,on1,on2,more-parent,more-candidate,nine-on2}` and `tmp/profiling/trace3/`. MTP-off has no drafts. One-token outputs have no TPOT.

The combined CPU tests passed 1,763 cases. A2 HC and GDN tests passed 31 and 47 cases with six and seven automatic skips respectively. All 78 affected modules passed same-input graph replay against the reference at 8, 32, 80 and 128 rows. The mixed outputs differed within BF16 tolerance and the greedy continuations changed. See `tmp/test_results/hc/all.log`.

The MTP-off gain did not translate reliably to MTP3. D1 TPOT grew 5.31%. D2 output and total throughput dropped in seven of nine pairs. The mean drop was 7.12%. The effect varied with acceptance and time to the last completion. At 32 rows the measured aggregate mixer saving was only 0.28–0.63 ms per verification step. The extended data could not separate a reliable service gain from these variations. All associated production and test changes were removed before the next trial. A smaller row range warrants a separate test because replay at 8 and 16 rows saved 17.61 and 13.91 µs per call respectively.

## PT-20270101-05 Dynamic mixer restricted to at most 16 rows

Started 2027-01-01T07:53:12+08:00. Closed 2027-01-01T09:32:19+08:00. Parent `97549b567ab53c2405cd871d738d503067dedfe1` retains PT-20270101-01. The original PT-20270101-03 trial had already been removed.

A2 replay at 8 and 16 rows had the largest standalone savings. The second implementation kept the deferred dynamic graph selection for complete batches through 16 rows and the vendor mixer for larger batches, including the typical 32-row MTP3 verification step. D1 and D2 TPOT and both throughputs were primary. The probe on two DP ranks with four requests each executed 780 new intermediate mixes per rank over ten steps (`tmp/profiling/trace4/target-mix.txt`).

### MTP disabled, isolation

| Scenario | TTFT (ms) | TPOT (ms/token) | Output (tokens/s) | Total (tokens/s) | E2E (ms) | Draft acceptance | Measured prefix hits | Runs and ranges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Decode 16K/1K, pc 100%, c16 | 1316.1 → 1258.3 (-4.40%) | 24.77 → 23.43 (-5.38%) | 606.1571 → 644.9090 (+6.39%) | 10304.7 → 10963.5 (+6.39%) | 26658.9 → 25234.9 (-5.34%) | N/A | 99.2248% → 99.2248% (+0.000 pp) | 3 runs, TTFT 1307.2–1327.3 → 1221.7–1331.0, TPOT 24.70–24.80 → 23.30–23.60, output 596.59–612.16 → 641.74–647.21 |
| Decode 128K/1K, pc 100%, c16 | 1777.0 → 1724.7 (-2.94%) | 25.73 → 24.23 (-5.83%) | 577.3058 → 611.1707 (+5.87%) | 74472.5 → 78841.0 (+5.87%) | 28066.4 → 26511.8 (-5.54%) | N/A | 99.9031% → 99.9031% (+0.000 pp) | 3 runs, TTFT 1763.2–1800.9 → 1699.8–1744.5, TPOT 25.60–25.90 → 24.00–24.50, output 574.71–580.98 → 602.24–616.66 |

### MTP3, full regression against the parent

| Scenario | TTFT (ms) | TPOT (ms/token) | Output (tokens/s) | Total (tokens/s) | E2E (ms) | Draft acceptance | Measured prefix hits | Runs and ranges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Prefill 16K/1, pc 0%, c16 | 6155.8 → 6136.2 (-0.32%) | N/A | 1.5230 → 1.5271 (+0.27%) | 24955.1 → 25021.6 (+0.27%) | 6156.2 → 6136.7 (-0.32%) | 0.00% → 0.00% (+0.000 pp) | 0.0000% → 0.0000% (+0.000 pp) | 3 runs, TTFT 6131.8–6198.6 → 6113.9–6166.0 |
| Prefill 128K/1, pc 0%, c16 | 47151.6 → 47158.2 (+0.01%) | N/A | 0.1829 → 0.1829 (+0.04%) | 23970.1 → 23978.1 (+0.03%) | 47152.1 → 47158.7 (+0.01%) | 0.00% → 0.00% (+0.000 pp) | 0.0000% → 0.0000% (+0.000 pp) | 3 runs, TTFT 47086.0–47237.9 → 47111.7–47221.8 |
| Prefill 128K/1, pc 90%, c16 | 7124.7 → 7105.7 (-0.27%) | N/A | 1.4054 → 1.4093 (+0.28%) | 184216.5 → 184722.8 (+0.27%) | 7125.2 → 7106.2 (-0.27%) | 0.00% → 0.00% (+0.000 pp) | 89.9421% → 89.9421% (+0.000 pp) | 3 runs, TTFT 6987.4–7219.6 → 7010.9–7196.2 |
| Decode 16K/1K, pc 100%, c16 | 1334.9 → 1326.9 (-0.60%) | 11.97 → 11.93 (-0.28%) | 1140.5120 → 1145.1264 (+0.40%) | 19388.7 → 19467.1 (+0.40%) | 13546.4 → 13533.7 (-0.09%) | 71.57% → 71.76% (+0.184 pp) | 99.2248% → 99.2248% (+0.000 pp) | 3 runs, TTFT 1321.8–1360.5 → 1295.3–1370.7, TPOT 10.50–13.10 → 10.30–12.90, output 1089.73–1227.16 → 993.11–1357.97 |
| Decode 128K/1K, pc 100%, c16 | 1870.1 → 1803.1 (-3.58%) | 13.93 → 14.20 (+1.91%) | 873.1472 → 823.4078 (-5.70%) | 112636.0 → 106219.6 (-5.70%) | 16118.9 → 16308.3 (+1.17%) | 65.16% → 59.70% (-5.461 pp) | 99.9031% → 99.9031% (+0.000 pp) | 3 runs, TTFT 1829.3–1934.0 → 1767.7–1859.7, TPOT 11.60–18.20 → 12.40–15.40, output 629.43–1001.44 → 656.49–1019.90 |
| End-to-end 16K/1K, pc 0%, c16 | 6219.5 → 6219.9 (+0.01%) | 12.10 → 11.73 (-3.03%) | 663.9859 → 685.0017 (+3.17%) | 11287.8 → 11645.0 (+3.17%) | 18580.4 → 18200.8 (-2.04%) | 65.03% → 67.40% (+2.378 pp) | 0.0000% → 0.0000% (+0.000 pp) | 3 runs, TTFT 6212.0–6225.7 → 6218.5–6222.3, TPOT 11.90–12.40 → 11.00–12.50, output 604.94–693.91 → 632.30–784.70 |
| End-to-end 128K/1K, pc 50%, c16 | 25677.8 → 25648.5 (-0.11%) | 10.27 → 9.20 (-10.39%) | 290.0803 → 295.7960 (+1.97%) | 37420.4 → 38157.7 (+1.97%) | 36168.5 → 35072.7 (-3.03%) | 65.75% → 70.59% (+4.843 pp) | 49.9027% → 49.9027% (+0.000 pp) | 3 runs, TTFT 25561.7–25790.3 → 25594.5–25736.1, TPOT 10.00–10.50 → 8.90–9.40, output 283.21–294.98 → 294.98–296.84 |

### MTP3, all nine paired input sets for the extended cases

| Scenario | TTFT (ms) | TPOT (ms/token) | Output (tokens/s) | Total (tokens/s) | E2E (ms) | Draft acceptance | Measured prefix hits | Runs and ranges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Decode 16K/1K, pc 100%, c16 | 1322.0 → 1320.7 (-0.10%) | 11.50 → 11.67 (+1.45%) | 1112.1973 → 1072.4854 (-3.57%) | 18907.4 → 18232.3 (-3.57%) | 13087.8 → 13261.1 (+1.32%) | 74.36% → 72.74% (-1.613 pp) | 99.2248% → 99.2248% (+0.000 pp) | 9 runs, TTFT 1288.4–1384.5 → 1286.0–1385.4, TPOT 10.30–13.10 → 10.30–12.90, output 746.20–1257.98 → 725.04–1357.97 |
| Decode 128K/1K, pc 100%, c16 | 1808.1 → 1818.2 (+0.56%) | 13.18 → 13.33 (+1.18%) | 964.9630 → 886.6630 (-8.11%) | 124480.2 → 114379.5 (-8.11%) | 15283.3 → 15461.0 (+1.16%) | 68.84% → 66.85% (-1.982 pp) | 99.9031% → 99.9031% (+0.000 pp) | 9 runs, TTFT 1750.3–1934.0 → 1767.7–1916.2, TPOT 11.60–18.20 → 11.40–15.40, output 629.43–1113.65 → 656.49–1036.44 |
| End-to-end 16K/1K, pc 0%, c16 | 6207.5 → 6219.5 (+0.19%) | 11.86 → 11.97 (+0.94%) | 684.0779 → 679.6548 (-0.65%) | 11629.3 → 11554.1 (-0.65%) | 18324.8 → 18447.7 (+0.67%) | 66.99% → 65.70% (-1.294 pp) | 0.0000% → 0.0000% (+0.000 pp) | 9 runs, TTFT 6185.3–6225.8 → 6183.1–6258.8, TPOT 11.00–12.40 → 11.00–12.70, output 604.94–722.20 → 606.52–784.70 |

Both versions completed all 96 MTP-off and 624 MTP3 requests with the expected lengths, prefix counts and concurrency. The nine-set table includes the first three. Draft acceptance is unavailable with speculation disabled. TPOT does not apply at one output token. See `tmp/benchmark_data/{off1d,off3d,on1,on3,more-parent,more-small,nine-on3}` and `tmp/runtime_logs/{isolate3,target3,extra-small}`.

CPU checks passed 1,763 tests. The A2 HC suite passed 32 with six automatic skips. Graph replay at 17 and 32 rows matched the original path exactly for 78 checkpoint modules. Smaller shapes passed BF16 limits against the reference. See `tmp/test_results/small/all.log` and `npu.log`.

The MTP-off improvements and the E2 gains were insufficient to retain this change. Mean MTP3 D2 throughput dropped 8.11% with six of nine pairs slower, despite keeping the vendor path at 32 rows. Some requests still pass through smaller graphs as the active set changes. The observed draft counters and completion tails vary, and the precise contribution of rounding is unresolved. Removed the implementation and all related test and operator documentation changes. Restored the inference tree of `0344d8ffedc1ac6169877a346a2886502c6f0af9`.
