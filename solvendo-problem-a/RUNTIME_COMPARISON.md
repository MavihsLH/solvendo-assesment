# Runtime Comparison — Solvendo Problem A (Single-Core Inference)

Comparing single-core (`OMP_NUM_THREADS=1`, `taskset -c 0` on Linux) end-to-end inference performance (`./run.sh register_a.csv register_b.csv matches.csv`) across environments.

## Summary Table

| Environment | CPU Specs | Load+Norm | Blocking | Features | Stage1+Group+Stage2 | Write | Script Total | Wall (`real`) | Pairs | Relative vs Local |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Local System (V2, from `RESULTS_V2.md`)** | Local host (1-core env vars) | 3.41s | 11.35s | 21.59s | 17.98s | 0.03s | **54.35s** | — | — | **1.00×** |
| **Google Colab (Free CPU)** | `AMD EPYC 7B12` (2 vCPUs, 2 threads/core) | 4.43s | 16.21s | 30.19s | 24.18s | 0.03s | **75.03s** | 76.513s (`1m16.513s`) | 31,332 | **1.38×** |
| **GitHub Codespaces (Free 2-Core)** | `AMD EPYC 7763 64-Core Processor` (2 vCPUs, 2 threads/core) | 5.00s | 16.15s | 36.34s | 24.79s | 0.03s | **82.31s** | 84.604s (`1m24.604s`) | 31,332 | **1.51×** |
| **Google Cloud Shell** | `Intel(R) Xeon(R) CPU @ 2.20GHz` (2 vCPUs, 2 threads/core, Python 3.12.3) | 6.53s | 32.65s | 87.60s | 41.66s | 0.09s | **168.53s** | 170.628s (`2m50.628s`) | 31,332 | **3.10×** |

---

## Key Takeaways

1. **Deterministic Output:** All three cloud Linux environments (`taskset -c 0`) produced the exact same **31,332** pairs.
2. **Colab vs. Codespaces:** Both run on modern AMD EPYC (Zen 2 / Zen 3) vCPUs and finish in **~75–82s**, roughly **1.4–1.5×** slower than the local baseline.
3. **Why Cloud Shell is ~2.2× slower than Colab/Codespaces (`168.53s`):** Cloud Shell runs on an older, low-clock `Intel Xeon @ 2.20GHz` (likely Broadwell/Skylake generation) with heavily throttled/shared single-thread performance — `Features` alone jumped from `30.19s` (Colab) to `87.60s`.

---

## Detailed Logs

### 1. Local System (Baseline from `RESULTS_V2.md`)
- **Stage Breakdown:** `Load+Norm=3.41s | Blocking=11.35s | Features=21.59s | Stage1+Group+Stage2=17.98s | Write=0.03s | Total=54.35s`

### 2. Google Colab (Free CPU)
- **Date:** 2026-12-05
- **CPU:** `AMD EPYC 7B12` (`CPU(s): 2`, `On-line CPU(s) list: 0,1`, `Thread(s) per core: 2`, `NUMA node0 CPU(s): 0,1`)
- **Command:** `time taskset -c 0 ./run.sh register_a.csv register_b.csv matches.csv`
- **Output:**
  - `Timing (s): Load+Norm=4.43 | Blocking=16.21 | Features=30.19 | Stage1+Group+Stage2=24.18 | Write=0.03 | Total=75.03 | Pairs=31,332`
  - `real 1m16.513s | user 1m15.506s | sys 0m0.672s`
- **Format Check:** `OK: matches.csv is well-formed — 31,332 unique pairs.`

### 3. GitHub Codespaces (Free 2-Core)
- **Date:** 2026-12-05
- **CPU:** `AMD EPYC 7763 64-Core Processor` (`CPU(s): 2`, `On-line CPU(s) list: 0,1`, `Thread(s) per core: 2`, `NUMA node0 CPU(s): 0,1`)
- **Command:** `time taskset -c 0 ./run.sh register_a.csv register_b.csv matches.csv`
- **Output:**
  - `Timing (s): Load+Norm=5.00 | Blocking=16.15 | Features=36.34 | Stage1+Group+Stage2=24.79 | Write=0.03 | Total=82.31 | Pairs=31,332`
  - `real 1m24.604s | user 1m20.598s | sys 0m1.813s`

### 4. Google Cloud Shell
- **Date:** 2026-12-05
- **CPU:** `Intel(R) Xeon(R) CPU @ 2.20GHz` (`CPU(s): 2`, `On-line CPU(s) list: 0,1`, `Thread(s) per core: 2`, `NUMA node0 CPU(s): 0,1`), `Python 3.12.3`
- **Command:** `time taskset -c 0 ./run.sh register_a.csv register_b.csv matches.csv`
- **Output:**
  - `Timing (s): Load+Norm=6.53 | Blocking=32.65 | Features=87.60 | Stage1+Group+Stage2=41.66 | Write=0.09 | Total=168.53 | Pairs=31,332`
  - `real 2m50.628s | user 2m35.496s | sys 0m2.636s`
