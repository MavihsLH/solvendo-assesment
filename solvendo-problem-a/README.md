# Solvendo Problem A — The Reconciler

A fast, **single-core**, **offline** entity resolution pipeline that reconciles company records across two ~50,000-row CSV registers (`register_a.csv` and `register_b.csv`) and outputs predicted `(a_record_id, b_record_id)` pairs (`matches.csv`).

- **Stage-2 Out-of-Fold F1 (5-fold `GroupKFold`):** `0.9706` (`P = 0.9899`, `R = 0.9521`, 95% bootstrap CI `[0.9648, 0.9768]`)
- **Reported `claims.json` expectation:** `0.987` precision / `0.949` recall / `0.968` F1
- **Single-core inference runtime (50k × 50k):** `30.77s` local, `49.2s` Google Colab (EPYC 7B12), `50.3s` GitHub Codespaces (EPYC 7763), `77.0s` Google Cloud Shell (Xeon 2.20 GHz) — all comfortably under the 90s limit
- **Output (`matches.csv`):** `31,287` unique pairs, deterministic across environments, verified by `check_format.py`

---

## 1. Offline & Clean-Linux Setup

### Runtime vs. Installation
- **Runtime is 100% offline:** `run.sh`, `predict.py`, and `src/*.py` make **zero** network calls and load pre-trained LightGBM models directly from `model/stage1.lgb`, `model/stage2.lgb`, and `model/meta.json`.
- **Dependencies:** Python `3.10+` (tested on `3.12` and `3.13`) and the 5 packages in `requirements.txt` (`numpy>=1.26`, `scipy>=1.13`, `rapidfuzz>=3.9`, `lightgbm>=4.3`, `scikit-learn>=1.5`).
  - *Note for ultra-minimal Linux containers:* `lightgbm` requires `libgomp1` (`libgomp.so.1`), which is already present on most Linux distributions.

### Option A — Air-Gapped / Offline Linux Installation (Pre-downloaded Wheels)
On a connected machine matching the target Linux architecture (e.g., `x86_64` / `manylinux_2_17_x86_64`):
```bash
mkdir -p wheels
pip download -r requirements.txt -d wheels
```

Copy the `solvendo-problem-a/` directory (including `wheels/` and `model/`) to the offline Linux machine, then install without network access:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --no-index --find-links=wheels -r requirements.txt
chmod +x run.sh
```

### Option B — Standard Installation (Online Setup Before Offline Run)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
chmod +x run.sh
```
*(If packages are already installed globally in `python3`, `run.sh` automatically falls back to `python3` when `.venv/bin/python3` is absent.)*

---

## 2. Running Inference & Validation

### Run Single-Core Inference
`run.sh` exports `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, and `LOKY_MAX_CPU_COUNT=1`, and invokes `predict.py` with `num_threads=1`:

```bash
./run.sh register_a.csv register_b.csv matches.csv
```

To explicitly pin execution to a single CPU core on Linux:
```bash
taskset -c 0 ./run.sh register_a.csv register_b.csv matches.csv
```

### Validate Output Format
```bash
python3 check_format.py matches.csv
```
Expected output:
```text
OK: matches.csv is well-formed — 31,287 unique pairs.
```

### Optional: Exploratory Data Analysis & Retraining
```bash
python3 eda.py
python3 train.py
```
`train.py` runs 5-fold `GroupKFold` CV (grouped by `a_record_id`), evaluates Stage-1 and Stage-2 OOF metrics over the full 50k × 50k candidate graph, tunes the end-to-end F1 threshold, and writes `model/stage1.lgb`, `model/stage2.lgb`, and `model/meta.json`.

---

## 3. Architecture & Pipeline Design

Comparing all $50{,}000 \times 50{,}000 = 2.5 \times 10^9$ pairs directly on one CPU core is infeasible, and the registers exhibit heavy real-world noise (missing names, full company rebrands sharing an incorporation date/location, swapped `city`/`address_line` values, 3-letter city codes, dotted business abbreviations, and ambiguous `DD/MM/YYYY` vs. `MM/DD/YYYY` dates). The pipeline generalizes cleanly to unseen registers with zero hardcoded dataset lookups:

1. **Normalization & Dynamic Field Repair (`src/normalize.py`)**
   - Repairs swapped `city` / `address_line` fields (including one-sided swaps when `address_line` is empty), strips sentinels (`-`, `N/A`), and extracts street number and canonical street type.
   - Expands dotted/abbreviated tokens (e.g., `intl.`, `inds.`, `engg.`, `elec.`, `chem.`, `o/s`, `pvt.`, `pte.`) and parses legal suffixes (`LTD`, `PVT_LTD`, `PTE_LTD`, `CORP`, `INC`, `GMBH`, `SA`, `SARL`, `KK`, `BV`, `NV`, etc.).
   - Infers canonical city names (e.g., 3-letter codes such as `PAR`, `SIN`, `ROT`) and missing jurisdictions dynamically from the input registers at runtime.
   - Parses multiple date formats (`YYYY-MM-DD`, `DD/MM/YYYY`, `MM/DD/YYYY`, `D Mon YYYY`, `YYYY`) while preserving `(month, day)` ambiguity sets for slash dates.

2. **Multi-Pass Blocking & Stage-0 Gate (`src/blocking.py`)**
   - **Pass 1 (Vectorized Char TF-IDF):** `char_wb` `(3, 4)` n-grams over `core_name`, selecting top-$8$ B-candidates per A-record with cosine similarity $\ge 0.32$.
   - **Pass 2 & 3 (Inverted Indices):** Consonant-skeleton phonetic keys + jurisdiction, first-token 4-char prefix, exact full-date + jurisdiction/city, exact street address + city/jurisdiction, city + year, and blank-name recovery indices.
   - **Vectorized Conflict Pruning & Stage-0 Gate:** Drops pairs with conflicting raw jurisdictions or >2-year incorporation gaps when character cosine similarity is low, then runs a fast pre-filter using `char_cos`, C++ `JaroWinkler`, and cheap structured rebrand checks (date/address/city+year).
   - Funnel on the 50k × 50k registers: `1,190,338` raw blocked → `1,077,906` Stage-0 survivors (`96.73%` recall on `sample_key.csv`).

3. **Pairwise & Metadata Specificity Features (`src/features.py`)**
   - Extracts **39** `float32` features per surviving pair:
     - String & token similarities (`tfidf_char_cos`, `tfidf_word_cos`, RapidFuzz `ratio`, `token_sort_ratio`, `token_set_ratio`, `partial_ratio`, `JaroWinkler`, `Levenshtein`, `nospace_ratio`, first-token similarities, soft-IDF Jaccard, length/token diffs, prefix truncation).
     - Structured alignment & conflict signals (`jur_raw_state`, `jur_inf_state`, `legal_form_state`, `city_state`, `city_sim`, `street_num_state`, `addr_sim`, `year_state`, `year_abs_diff`, `full_date_state`, `both_present_field_count`, `structured_conflict_count`, `addr_exact_match`).
     - Dynamic specificity frequencies (`log_city_freq`, `log_city_year_freq`, `log_fulldate_loc_freq`, `log_addr_freq`, `log_name_freq_a`, `log_name_freq_b`) so rare exact date+city co-occurrences help identify rebrands without hurting common-city precision.

4. **Two-Stage LightGBM with Competition Features (`src/modeling.py`)**
   - **Stage-1 LightGBM (`model/stage1.lgb`):** Scores all Stage-0 survivors (`1,077,906` pairs) on the 39 pairwise features to produce probability $p_1$.
   - **Bipartite Competition Features:** Computes **18** vectorized A-side and B-side group statistics (`p1`, `logit_p1`, smoothed ratios `p1 / (max + 0.05)`, softmax-style shares `p1 / (sum + 0.10)`, logit margins to group max, second-best gaps, ranks, and counts $> 0.5$) across the full 50k × 50k candidate graph.
   - **Stage-2 LightGBM (`model/stage2.lgb`):** Scores candidates passing `p1 >= 0.005` (`41,430` pairs) using all `39 + 18 = 57` features, with `monotone_constraints=+1` on `p1` and `logit_p1`, predicting a match when `p2 >= 0.405`.

---

## 4. Benchmarks & Evaluation Summary

### Cross-Environment Single-Core Runtime (V3)
All environments ran `./run.sh register_a.csv register_b.csv matches.csv` pinned to 1 core and produced the exact same candidate funnel (`1,190,338 -> 1,077,906 -> 41,430`) and **31,287** output pairs:

| Environment | CPU | Script Total | Wall (`real`) |
|---|---|---:|---:|
| **Local Host** | 1-core env vars | **30.77s** | — |
| **Google Colab (Free CPU)** | AMD EPYC 7B12 | **47.52s** | 49.211s |
| **GitHub Codespaces (2-Core)** | AMD EPYC 7763 | **48.43s** | 50.315s |
| **Google Cloud Shell** | Intel Xeon @ 2.20GHz | **74.63s** | 76.974s |

### Version Evolution (V1 → V2 → V3)

| Metric | V1 | V2 | V3 |
|---|---:|---:|---:|
| Candidate Funnel (Raw → S0 → S2) | 1.91M → — → 1.91M | 1.47M → — → 1.47M | **1.19M → 1.08M → 41.4k** |
| Stage-2 OOF F1 (`sample_key.csv`) | 0.9695 | 0.9717 | **0.9706** (`P=0.9899`, `R=0.9521`) |
| OOF False Positives (2,500 A) | 25 | 20 | **16** |
| Local 1-Core Inference | 54.90s | 54.35s | **30.77s** |

### Multiplicity Sanity Check (`matches.csv` vs. `sample_key.csv`)

| Matches per A-record | Predicted (50,000 A) | Ground Truth (2,500 A) |
|---|---:|---:|
| 0 matches | 19,937 (39.87%) | 920 (36.80%) |
| 1 match | 28,863 (57.73%) | 1,514 (60.56%) |
| 2 matches | 1,176 (2.35%) | 63 (2.52%) |
| 3+ matches | 24 (0.05%) | 3 (0.12%) |

---

## 5. Directory Structure

```text
solvendo-problem-a/
├── run.sh                   # Single-core POSIX entrypoint (LF line endings)
├── predict.py               # Offline single-core inference script (no pandas)
├── train.py                 # 5-fold GroupKFold training, threshold tuning, model export
├── eda.py                   # Full-dataset exploratory data analysis
├── check_format.py          # Output CSV validator
├── requirements.txt         # Minimal Python dependencies
├── SETUP.md                 # Concise offline/clean-Linux install guide
├── README.md                # Full documentation & setup guide
├── claims.json              # Expected precision, recall, F1, and measurement methodology
├── matches.csv              # Generated predictions (31,287 unique pairs)
├── documentation.html       # Visual V1 -> V3 engineering notes
├── documentation.pdf        # Printable PDF export of engineering notes
├── RESULTS.md               # V1 benchmark & EDA report
├── RESULTS_V2.md            # V2 accuracy & ablation report
├── RESULTS_V3.md            # V3 speed optimization report
├── RUNTIME_COMPARISON.md    # Cross-cloud single-core runtime benchmarks
├── model/
│   ├── stage1.lgb           # Trained Stage-1 LightGBM booster
│   ├── stage2.lgb           # Trained Stage-2 LightGBM booster
│   └── meta.json            # Feature lists, optimal threshold (0.405), CV metrics
└── src/
    ├── __init__.py
    ├── normalize.py         # Text/date/address repair & dynamic city/jur inference
    ├── blocking.py          # Multi-pass blocking + vectorized pruning + Stage-0 gate
    ├── features.py          # 39 pairwise & specificity features
    └── modeling.py          # Stage-1/2 LightGBM configs & A/B competition features
```
