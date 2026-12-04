# Solvendo Problem A — V3 Speed Optimization Report (V2 vs V3)

## 1. V2 vs V3 Comparison

| Metric | V2 | V3 |
|---|---|---|
| Raw Blocked Candidates | 1,468,238 (29.36/A) | **1,190,338 (23.81/A)** |
| Stage-0 Surviving Candidates | — | **1,077,906 (21.56/A)** |
| Stage-2 Scored Candidates (`p1 >= 0.005`) | 1,468,238 | **41,430** |
| Blocking Recall (`sample_key.csv`) | 1,600 / 1,649 (97.03%) | 1,596 / 1,649 (96.79%) |
| Stage-0 Recall (`sample_key.csv`) | — | 1,595 / 1,649 (96.73%, -1 TP) |
| Stage-1 OOF (P / R / F1) | 0.9893 / 0.9503 / 0.9694 | 0.9843 / 0.9497 / 0.9667 (`tau=0.275`) |
| Stage-2 OOF (P / R / F1) | 0.9875 / 0.9563 / 0.9717 | **0.9899 / 0.9521 / 0.9706** (`tau=0.405`) |
| Stage-2 Bootstrap 95% CI (F1) | [0.9656, 0.9775] | **[0.9648, 0.9768]** |
| False Positives (OOF) | 20 | **16** |
| Inference `Load+Norm` | 3.41s | 3.34s |
| Inference `Blocking` | 11.35s | **9.09s** |
| Inference `Stage0` | — | **0.94s** |
| Inference `Features` | 21.59s | **13.45s** |
| Inference `Stage1` + `GroupStats` + `Stage2` | 17.98s | **3.85s** (`3.06s` + `0.58s` + `0.21s`) |
| Inference `Write` | 0.03s | 0.03s |
| **Total Inference Time (1 core, local)** | **54.35s** | **30.77s** |

---

## 2. Format Check & Multiplicity Distribution

```text
OK: solvendo-problem-a\matches.csv is well-formed — 31,287 unique pairs.
```

| Matches per A-record | Predicted (`matches.csv`, 50,000 A-records) | Ground Truth (`sample_key.csv`, 2,500 A-records) |
|---|---|---|
| 0 matches | 19,937 (39.87%) | 920 (36.80%) |
| 1 match | 28,863 (57.73%) | 1,514 (60.56%) |
| 2 matches | 1,176 (2.35%) | 63 (2.52%) |
| 3+ matches | 24 (0.05%) | 3 (0.12%) |
