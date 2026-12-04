# Setup & Offline Execution Guide — Solvendo Problem A (The Reconciler)

## 1. Environment Requirements
- Python 3.10+ (tested on Python 3.13)
- Pre-installed or offline-cached wheels for:
  - `numpy`
  - `scipy`
  - `rapidfuzz`
  - `lightgbm`
  - `scikit-learn`

## 2. Offline / Clean-Linux Installation

### Option A: Download wheels on a connected machine, install offline on target Linux
On a machine with internet access (matching target Linux architecture, e.g., `x86_64` / `manylinux_2_17_x86_64`):
```bash
mkdir -p wheels
pip download -r requirements.txt -d wheels
```

Copy the repository (including `wheels/` and `model/`) to the offline Linux machine, then run:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --no-index --find-links=wheels -r requirements.txt
chmod +x run.sh
```

### Option B: Standard online install (when network is available)
```bash
pip install -r requirements.txt
chmod +x run.sh
```

## 3. Running Inference (Single-Core)
`run.sh` enforces single-core execution (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `LOKY_MAX_CPU_COUNT=1`) and invokes `predict.py` with `n_jobs=1` / `num_threads=1`:

```bash
./run.sh register_a.csv register_b.csv matches.csv
```

Or pinned explicitly to CPU core 0 on Linux:
```bash
taskset -c 0 ./run.sh register_a.csv register_b.csv matches.csv
```

## 4. Validating Output Format
```bash
python3 check_format.py matches.csv
```
Expected output: `OK: matches.csv is well-formed — <N> unique pairs.`

## 5. Retraining (Optional)
```bash
python3 eda.py
python3 train.py
```
`train.py` runs 5-fold `GroupKFold` CV (grouped by `a_record_id`), tunes the optimal end-to-end F1 threshold, and writes `model/stage1.lgb`, `model/stage2.lgb`, and `model/meta.json`.
