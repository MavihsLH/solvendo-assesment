# Solvendo Problem A — Pipeline Outputs & Benchmark Summary

## 1. Repository & Model Files (`solvendo-problem-a/`)

- `run.sh`: POSIX bash entrypoint (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `LOKY_MAX_CPU_COUNT=1`; LF line endings).
- `SETUP.md`: Clean-Linux / offline wheel installation and execution instructions.
- `requirements.txt`: Pinned dependencies (`numpy==2.4.3`, `scipy==1.17.1`, `rapidfuzz==3.14.7`, `lightgbm==4.7.0`, `scikit-learn==1.9.1`).
- `eda.py`: Phase 1 full-dataset EDA script.
- `train.py`: Offline 5-fold `GroupKFold` training, threshold optimization, bootstrap CI, error analysis, and model export.
- `predict.py`: Single-core inference entrypoint (no `pandas`).
- `src/normalize.py`: Field repair, dynamic city-abbreviation & jurisdiction inference, legal suffix parsing, date parsing.
- `src/blocking.py`: Multi-pass vectorized candidate generation (char TF-IDF + inverted indices).
- `src/features.py`: 31 pairwise string, soft-IDF token, and structured-alignment features.
- `src/modeling.py`: Two-stage LightGBM + vectorized NumPy A-side & B-side competition features.
- `model/stage1.lgb`, `model/stage2.lgb`, `model/meta.json`: Trained models, feature names, optimal F1 threshold (`0.365`), and CV metrics.
- `matches.csv`: Generated output (`31,612` unique pairs, headerless UTF-8, verified by `check_format.py`).

---

## 2. Phase 1: Full-Dataset EDA (`python eda.py`)

```text
========================================================================
1. ROW COUNTS
========================================================================
register_a.csv : 50,000
register_b.csv : 50,000
sample_key.csv : 2,569

========================================================================
2. SAMPLE_KEY MULTIPLICITY
========================================================================
Unique a_record_id in sample_key: 2,500
Total positive (a, b) pairs     : 1,649
  A-records with 0 matches: 920
  A-records with 1 matches: 1,514
  A-records with 2 matches: 63
  A-records with 3+ matches: 3
Unique b_record_id matched      : 1,647
B-record multiplicity dist      : {1: 1645, 2: 2}

========================================================================
3. MISSINGNESS RATES PER COLUMN
========================================================================
  record_id     : A= 0.00% missing | B= 0.00% missing
  name          : A= 0.63% missing | B= 0.65% missing
  jurisdiction  : A= 8.29% missing | B= 8.15% missing
  city          : A=22.23% missing | B=22.23% missing
  address_line  : A=54.78% missing | B=55.02% missing
  incorporated  : A=37.80% missing | B=37.64% missing
  registry_ref  : A=71.87% missing | B=72.28% missing

========================================================================
4. CORRUPTION FREQUENCIES ON TRUE POSITIVES
========================================================================
Total TP pairs: 1649
Swapped city/addr in A: 1 (0.06%), in B: 4 (0.24%)
Jurisdiction: match=1405 (85.20%), mismatch=0 (0.00%), one_missing=231 (14.01%), both_missing=13 (0.79%)
Date: exact=298 (18.07%), slash_ambig_match=119 (7.22%), year_only=210 (12.73%), md_conflict=0 (0.00%), year_conflict=2 (0.12%), missing=1020 (61.86%)

Date format inventory (A): {'EMPTY': 18900, 'DD/MM/YYYY_or_MM/DD/YYYY': 12305, 'YYYY-MM-DD': 6246, 'YYYY': 6219, 'D_Mon_YYYY': 6203, 'OTHER(-)': 76, 'OTHER(N/A)': 51}
Date format inventory (B): {'EMPTY': 18819, 'DD/MM/YYYY_or_MM/DD/YYYY': 12447, 'YYYY-MM-DD': 6242, 'YYYY': 6189, 'D_Mon_YYYY': 6151, 'OTHER(N/A)': 76, 'OTHER(-)': 76}

Name Levenshtein sim: min=0.000, p01=0.217, p05=0.448, p50=0.933
Name JaroWinkler sim: min=0.000, p01=0.577, p05=0.709, p50=0.982
```

---

## 3. Training & 5-Fold GroupKFold CV (`python -u train.py`)

```text
[1/6] Load + Normalize: 2.74s
[2/6] Blocking: 9.20s | total_cands=1,907,776 | avg_per_a=38.16
      Blocking recall on sample_key: 1598/1649 (96.91%)
[3/6] Feature extraction (1,907,776 x 31): 43.78s
      Labeled candidate pairs: 95,855 (positives: 1,598)
      Stage-1 Fold 0: best_iter=132
      Stage-1 Fold 1: best_iter=154
      Stage-1 Fold 2: best_iter=140
      Stage-1 Fold 3: best_iter=132
      Stage-1 Fold 4: best_iter=232
[4/6] Stage-1 5-fold CV done in 48.11s (mean best_iter=158.0)
      Stage-2 Fold 0: best_iter=173
      Stage-2 Fold 1: best_iter=236
      Stage-2 Fold 2: best_iter=150
      Stage-2 Fold 3: best_iter=174
      Stage-2 Fold 4: best_iter=144
[5/6] Stage-2 5-fold CV done in 6.72s (mean best_iter=175.4)

========================================================================
END-TO-END OOF EVALUATION (Recall denominator = all 1,649 GT positives)
========================================================================
Stage-1 OOF (tau=0.365): P=0.9842, R=0.9448, F1=0.9641
Stage-2 OOF (tau=0.365): P=0.9844, R=0.9551, F1=0.9695
Bootstrap 95% CI (Stage-2): P=[0.9783, 0.9901], R=[0.9454, 0.9655], F1=[0.9637, 0.9756]
[6/6] Saved models to model/

========================================================================
TOP 15 FEATURES (Stage-2 Gain)
========================================================================
  p1                          :     108617.9
  p1_a_ratio_max              :      13940.0
  p1_b_ratio_max              :       9398.9
  p1_b_max                    :        585.9
  p1_b_diff_second            :        576.3
  p1_a_max                    :        273.2
  p1_a_diff_max               :        224.1
  p1_a_diff_second            :        208.2
  p1_b_diff_max               :        181.0
  p1_b_second_max             :        128.1
  p1_b_rank                   :        105.6
  core_jw                     :         88.9
  p1_a_second_max             :         79.4
  p1_a_cnt_gt_05              :         54.3
  core_ratio                  :         51.7

========================================================================
ERROR ANALYSIS: 15 REPRESENTATIVE FALSE POSITIVES (total FP=25)
========================================================================
  p1=0.978 p2=0.995 | A: A025265 'Oriel Imports Fasteners Pte Ltd' [,,,2013]
                      | B: B004876 'Oriel Imports Fasteners Pte Ltd' [SG,Singapore,,]
  p1=0.992 p2=0.986 | A: A038658 'Pelell Intl. Fasteners INC' [SG,,,04/09/2016]
                      | B: B010385 'Pelell International Fasteners Inc' [SG,,,]
  p1=0.493 p2=0.975 | A: A016188 'Shantura Brothers Ceramics Pte Ltd' [SG,Singapore,216 Export Promotion Zone, Singapore,]
                      | B: B030829 'Shantura Brothers Chemicals Pte Ltd' [,Singapore,,09/16/1961]
  p1=0.965 p2=0.942 | A: A001905 'Hirayx Steel LTD' [GB,Birmingham,311 Works, Birmingham,09/01/1999]
                      | B: B048498 'HIRAYX STEEL LIMITED' [,,,]
  p1=0.689 p2=0.935 | A: A036138 'Rafter Exports Resins Ltda' [BR,Sao Paulo,,02/02/1987]
                      | B: B026185 'Chitzon Finance Ltda' [BR,Sao Paulo,,02/02/1987]
  p1=0.147 p2=0.922 | A: A045836 'Gautesh Global Power Pte Limited' [SG,Singapore,21 Tower, Singapore,]
                      | B: B036658 'Varind Exports Resins Pte Ltd' [SG,,21 Tower, Singapore,06/25/1981]
  p1=0.939 p2=0.918 | A: A013308 'Xanzon International Minerals B.V' [NL,ROT,,07/24/1988]
                      | B: B033963 'Xanzon Internatio' [NL,Rotterdam,106 Phase II, Rotterdam,]
  p1=0.235 p2=0.883 | A: A049590 'Hirayx and Sons Steel Limited' [,Ahmedabad,,22/10/1999]
                      | B: B036925 'Bharavi Agro Limited' [IN,,335 Business Park, Ahmedabad,1999-10-22]
  p1=0.144 p2=0.870 | A: A016009 'ravell united systems ltd' [GB,,,]
                      | B: B036469 'Ravell United P' [GB,Birmingham,,]
  p1=0.229 p2=0.856 | A: A038144 'Peleen & Co Holdings PTE LTD' [SG,Singapore,,]
                      | B: B000459 'Beleen & Co Holdings Pte. Ltd.' [SG,,,2024]
  p1=0.989 p2=0.746 | A: A032522 'Joross International Bearings Limited' [GB,Manchester,,1968]
                      | B: B026145 'Joross Intl. Bearings Ltd.' [GB,,,]
  p1=0.989 p2=0.720 | A: A023716 'praszon  group alloys sa' [BR,,,2004]
                      | B: B032610 'PRASZON GROUP ALLOYS S.A' [BR,,,]
  p1=0.021 p2=0.716 | A: A016987 'Shantoda Finance PLC' [GB,Leeds,,1957]
                      | B: B048315 '' [GB,Leeds,,27/10/1957]
  p1=0.694 p2=0.714 | A: A003110 'Yarrow Allied Marine Pte Ltd' [SG,Singapore,,1970-12-24]
                      | B: B027439 'Kritiwan and Sons Minerals Pte. Ltd.' [SG,Singapore,88 Trade Centre, Singapore,12/24/1970]
  p1=0.045 p2=0.633 | A: A001936 'Prasika Exports Solutions KK' [,,,1990-07-03]
                      | B: B031431 'Prasesh & Co Technologies KK' [JP,,,03/07/1990]

========================================================================
ERROR ANALYSIS: 15 REPRESENTATIVE FALSE NEGATIVES IN BLOCKED (total blocked FN=23, unblocked=51)
========================================================================
  p1=0.000 p2=0.000 | A: A001216 'Lintel Logistics Ltda' [BR,Sao Paulo,,]
                      | B: B046661 'Lintel Imports Infrastructure Ltda' [BR,,,1981]
  p1=0.000 p2=0.000 | A: A026103 'Varuna Brothers Power PLC' [GB,,,1977-04-22]
                      | B: B023929 'Varan Group Holdings PLC' [GB,Birmingham,,]
  p1=0.001 p2=0.000 | A: A006289 'Kritiith  Overseas Pigments Pte Ltd' [SG,Singapore,,2016]
                      | B: B025145 'Haloss International Ceramics Pte Ltd' [SG,Singapore,,06/16/2016]
  p1=0.001 p2=0.001 | A: A028737 'Lakshmi Industries Pte. Ltd.' [,Singapore,,]
                      | B: B047041 'Lakshmi nds Pte Ltd' [SG,Singapore,,]
  p1=0.005 p2=0.001 | A: A022248 'Ulmuna Group Alloys Pte. Ltd.' [SG,Singapore,230 Export Promotion Zone, Singapore,05/03/2005]
                      | B: B030429 'Dhanavi Imporst Castings Pte. Ltd.' [SG,Singapore,,2005]
  p1=0.001 p2=0.002 | A: A007784 'Arura  Imports Finance Private Limited' [IN,,106 Export Promotion Zone, Bengaluru,08/18/2015]
                      | B: B045751 'Shantavi Solutions Pvt. Ltd.' [IN,Bengaluru,,2015]
  p1=0.003 p2=0.002 | A: A041870 'Bharara & Sons Glass L.L.C.' [AE,Dubai,,1977]
                      | B: B047618 'XANOSS UNITED CAPITAL LLC.' [AE,Dubai,,19/06/1977]
  p1=0.103 p2=0.004 | A: A025020 'Crescent Finance SARL' [FR,Lyon,,27/05/2013]
                      | B: B046403 'YORZON GROUP ENGINEERING SARL' [FR,Lyon,,2013-05-27]
  p1=0.001 p2=0.004 | A: A034837 'Eriorn International Packaging KK' [JP,Fukuoka,,2000]
                      | B: B047384 'wenzon international chemicals kk' [JP,Fukuoka,,2000-06-01]
  p1=0.042 p2=0.005 | A: A033550 'Dhanesh Imports Chemicals GmbH' [DE,Berlin,390 Trade Centre, Berlin,2004]
                      | B: B010738 'Yasheen Motors GmbH' [DE,Berlin,390 Trade Centre, Berlin,19 Jun 2004]
  p1=0.001 p2=0.005 | A: A001335 'Faluna Brothers Electronics NV' [NL,Utrecht,,1959]
                      | B: B033798 'Ember & Co Capital N.V.' [NL,Utrecht,92 Works, Utrecht,1959-06-24]
  p1=0.006 p2=0.026 | A: A015765 'Joross Global Fisheries Limited' [GB,Birmingham,,1962-10-07]
                      | B: B037375 '' [GB,Birmingham,148 Compound, Birmingham,1962]
  p1=0.002 p2=0.028 | A: A046696 'Bharan Granite Private Limited' [,Hyderabad,,2006]
                      | B: B006954 'Quineen United Elec. Private Limited' [IN,Hyderabad,,06/20/2006]
  p1=0.002 p2=0.028 | A: A020924 'Sanjivani Overseas Fasteners SA' [FR,PAR,,1977]
                      | B: B023368 'Northgate United Alloys SA' [FR,Paris,23 Works, Paris,1977-12-18]
  p1=0.019 p2=0.041 | A: A014385 'Chitust Group Glass LLC' [US,New York,234 Tower, New York,]
                      | B: B018739 'Pinnacle Global Logistics LLC.' [US,234 Tower, New York,,15 Sep 1979]
```

---

## 4. Single-Core Inference, Format Check, and Multiplicity (`predict.py` + `check_format.py`)

```text
Timing (s): Load+Norm=2.71 | Blocking=8.83 | Features=31.88 | Stage1+Group+Stage2=11.44 | Write=0.03 | Total=54.90 | Pairs=31,612
OK: matches.csv is well-formed — 31,612 unique pairs.
```

Multiplicity distribution comparison:

| Matches per A-record | Predicted (`matches.csv`, 50,000 A-records) | Ground Truth (`sample_key.csv`, 2,500 A-records) |
|---|---|---|
| 0 matches | 19,659 (39.32%) | 920 (36.80%) |
| 1 match | 29,098 (58.20%) | 1,514 (60.56%) |
| 2 matches | 1,215 (2.43%) | 63 (2.52%) |
| 3+ matches | 28 (0.06%) | 3 (0.12%) |
