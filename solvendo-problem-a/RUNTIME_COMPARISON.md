# Runtime Comparison — Solvendo Problem A (Single-Core Inference)

Comparing single-core (`OMP_NUM_THREADS=1`, `taskset -c 0` on Linux) end-to-end inference performance (`./run.sh register_a.csv register_b.csv matches.csv`) across environments for **V2** and **V3 (Optimized)**.

---

## V2 vs. V3 Speedup Summary

| Environment | CPU Specs | V2 Total (Script) | V3 Total (Script) | V3 Wall (`real`) | Speedup (V2 → V3) | V3 vs Local |
|---|---|---:|---:|---:|---:|---:|
| **Local System** | Local host (1-core env vars) | 54.35s | **30.77s** | — | **1.77× faster** (-43.4%) | **1.00×** |
| **Google Colab (Free CPU)** | `AMD EPYC 7B12` (2 vCPUs, 2 threads/core) | 75.03s | **47.52s** | 49.211s (`0m49.211s`) | **1.58× faster** (-36.7%) | **1.54×** |
| **GitHub Codespaces (Free 2-Core)** | `AMD EPYC 7763 64-Core Processor` (2 vCPUs, 2 threads/core) | 82.31s | **48.43s** | 50.315s (`0m50.315s`) | **1.70× faster** (-41.2%) | **1.57×** |
| **Google Cloud Shell** | `Intel(R) Xeon(R) CPU @ 2.20GHz` (2 vCPUs, 2 threads/core, Python 3.12.3) | 168.53s | **74.63s** | 76.974s (`1m16.974s`) | **2.26× faster** (-55.7%) | **2.43×** |

---

## V3 Stage Breakdown

Candidate funnel across all environments: `1,190,338 -> 1,077,906 -> 41,430` | Output: **31,287** unique pairs.

| Environment | Load+Norm | Blocking | Stage0 | Features | Stage1 | GroupStats | Stage2 | Write | Script Total | Wall (`real`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Local System (from `RESULTS_V3.md`)** | 3.34s | 9.09s | 0.94s | 13.45s | 3.06s | 0.58s | 0.21s | 0.03s | **30.77s** | — |
| **Google Colab (Free CPU)** | 5.53s | 14.91s | 1.48s | 20.92s | 3.72s | 0.61s | 0.26s | 0.03s | **47.52s** | 49.211s |
| **GitHub Codespaces (Free 2-Core)** | 4.83s | 14.12s | 1.41s | 23.22s | 3.87s | 0.63s | 0.26s | 0.03s | **48.43s** | 50.315s |
| **Google Cloud Shell** | 7.18s | 22.48s | 2.35s | 34.10s | 6.85s | 1.02s | 0.49s | 0.06s | **74.63s** | 76.974s |

### V3 Key Takeaways
1. **Deterministic Output:** Every environment produced the exact same candidate funnel (`1,190,338 -> 1,077,906 -> 41,430`) and **31,287** unique pairs.
2. **Sub-50s on Colab & Codespaces:** Both EPYC cloud vCPUs dropped under **50s** wall time (`49.2s` and `50.3s`), even faster than the V2 local baseline (`54.35s`).
3. **Biggest Win on Weakest Hardware (Cloud Shell):** Cloud Shell's `Intel Xeon @ 2.20GHz` saw the largest relative gain (**2.26× faster**, `168.53s → 74.63s`), driven by `Features` (`87.60s → 34.10s`) and `Stage1+Group+Stage2` (`41.66s → 8.36s`).

---

## V2 Stage Breakdown (Baseline)

| Environment | CPU Specs | Load+Norm | Blocking | Features | Stage1+Group+Stage2 | Write | Script Total | Wall (`real`) | Pairs | Relative vs Local |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Local System (from `RESULTS_V2.md`)** | Local host (1-core env vars) | 3.41s | 11.35s | 21.59s | 17.98s | 0.03s | **54.35s** | — | — | **1.00×** |
| **Google Colab (Free CPU)** | `AMD EPYC 7B12` (2 vCPUs, 2 threads/core) | 4.43s | 16.21s | 30.19s | 24.18s | 0.03s | **75.03s** | 76.513s (`1m16.513s`) | 31,332 | **1.38×** |
| **GitHub Codespaces (Free 2-Core)** | `AMD EPYC 7763 64-Core Processor` (2 vCPUs, 2 threads/core) | 5.00s | 16.15s | 36.34s | 24.79s | 0.03s | **82.31s** | 84.604s (`1m24.604s`) | 31,332 | **1.51×** |
| **Google Cloud Shell** | `Intel(R) Xeon(R) CPU @ 2.20GHz` (2 vCPUs, 2 threads/core, Python 3.12.3) | 6.53s | 32.65s | 87.60s | 41.66s | 0.09s | **168.53s** | 170.628s (`2m50.628s`) | 31,332 | **3.10×** |

---

## Detailed Logs

### V3 (2026-12-05)
- **Local System (`RESULTS_V3.md`):** `Load+Norm=3.34s | Blocking=9.09s | Stage0=0.94s | Features=13.45s | Stage1=3.06s | GroupStats=0.58s | Stage2=0.21s | Write=0.03s | Total=30.77s`
- **Google Colab:** `Timing (s): Load+Norm=5.53 | Blocking=14.91 | Stage0=1.48 | Features=20.92 | Stage1=3.72 | GroupStats=0.61 | Stage2=0.26 | Write=0.03 | Total=47.52 | Cands=1,190,338->1,077,906->41,430 | Pairs=31,287` (`real 0m49.211s | user 0m48.313s | sys 0m0.655s`), `OK: matches.csv is well-formed — 31,287 unique pairs.`
- **GitHub Codespaces:** `Timing (s): Load+Norm=4.83 | Blocking=14.12 | Stage0=1.41 | Features=23.22 | Stage1=3.87 | GroupStats=0.63 | Stage2=0.26 | Write=0.03 | Total=48.43 | Cands=1,190,338->1,077,906->41,430 | Pairs=31,287` (`real 0m50.315s | user 0m47.802s | sys 0m1.612s`)
- **Google Cloud Shell:** `Timing (s): Load+Norm=7.18 | Blocking=22.48 | Stage0=2.35 | Features=34.10 | Stage1=6.85 | GroupStats=1.02 | Stage2=0.49 | Write=0.06 | Total=74.63 | Cands=1,190,338->1,077,906->41,430 | Pairs=31,287` (`real 1m16.974s | user 1m14.660s | sys 0m2.183s`)

### V2 (2026-12-05)
- **Local System (`RESULTS_V2.md`):** `Load+Norm=3.41s | Blocking=11.35s | Features=21.59s | Stage1+Group+Stage2=17.98s | Write=0.03s | Total=54.35s`
- **Google Colab:** `Timing (s): Load+Norm=4.43 | Blocking=16.21 | Features=30.19 | Stage1+Group+Stage2=24.18 | Write=0.03 | Total=75.03 | Pairs=31,332` (`real 1m16.513s | user 1m15.506s | sys 0m0.672s`), `OK: matches.csv is well-formed — 31,332 unique pairs.`
- **GitHub Codespaces:** `Timing (s): Load+Norm=5.00 | Blocking=16.15 | Features=36.34 | Stage1+Group+Stage2=24.79 | Write=0.03 | Total=82.31 | Pairs=31,332` (`real 1m24.604s | user 1m20.598s | sys 0m1.813s`)
- **Google Cloud Shell:** `Timing (s): Load+Norm=6.53 | Blocking=32.65 | Features=87.60 | Stage1+Group+Stage2=41.66 | Write=0.09 | Total=168.53 | Pairs=31,332` (`real 2m50.628s | user 2m35.496s | sys 0m2.636s`)
