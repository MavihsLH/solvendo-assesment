# Solvendo Problem A — V2 Optimization Report (V1 vs V2)

## 1. V1 Diagnostic Findings (`diagnose_v1.py`)

### Unblocked True Positives Breakdown (51 / 1,649)
- `rebrand_no_date_no_addr`: **37** (completely different company names with no shared date and no shared street number)
- `trunc_typo_abbrev`: **5**
- `blank_name`: **4**
- `rebrand_city_or_jur_year`: **3**
- `rebrand_exact_date`: **2**

### Per-Pass Blocking Ablation (V1)
- `pass1_tfidf_k8_030`: 397,466 cands | 1,471 TPs | 6 unique TPs
- `ft4_jur`: 631,443 cands | 1,090 TPs | **0 unique TPs** (removed in V2)
- `phon_jur`: 711,091 cands | 1,464 TPs | 5 unique TPs
- `nospace7`: 386,368 cands | 943 TPs | 2 unique TPs
- `rarest_jur`: 559,267 cands | 1,376 TPs | 1 unique TP (tightened to cap 20 in V2)
- `jur_yr_ft2`: 38,759 cands | 579 TPs | **0 unique TPs** (removed in V2)
- `city_snum`: 40,302 cands | 321 TPs | 9 unique TPs
- `city_yr`: 254,558 cands | 478 TPs | 10 unique TPs
- `jur_date`: 12,255 cands | 412 TPs | 6 unique TPs
- `city_date`: 6,847 cands | 317 TPs | 0 unique TPs

### Feature Timing Profile (200k pairs extrapolated to 1.91M)
- `JW(core)`: 0.08s (0.8s extrap)
- `4x fuzz.*(core)`: 0.72s (6.8s extrap)
- `2x DL(core, nospace)`: 0.80s (7.6s extrap)
- `Token JW loops`: 0.45s (4.3s extrap)
- `Address token_sort`: 0.06s (0.6s extrap)

### Dotted Tokens & Sentinels
- Top dotted tokens: `ltd.`, `pte.`, `llc.`, `co.`, `intl.`, `bros.`, `ltda.`, `inds.`, `corp.`, `ent.`, `inc.`, `engg.`, `elec.`, `pvt.`, `chem.`
- Sentinels: `('incorporated', '-'): 152`, `('incorporated', 'n/a'): 127`

---

## 2. V1 vs V2 Comparison

| Metric | V1 | V2 |
|---|---|---|
| Total Candidates (50k × 50k) | 1,907,776 (38.16/A) | **1,468,238 (29.36/A)** |
| Blocking Recall (sample_key) | 1,598 / 1,649 (96.91%) | **1,600 / 1,649 (97.03%)** |
| Stage-1 OOF (P / R / F1) | 0.9842 / 0.9448 / 0.9641 | **0.9893 / 0.9503 / 0.9694** |
| Stage-2 OOF (P / R / F1) | 0.9844 / 0.9551 / 0.9695 | **0.9875 / 0.9563 / 0.9717** |
| Stage-2 Optimal Threshold | 0.365 | 0.340 |
| Bootstrap 95% CI (F1) | [0.9637, 0.9756] | **[0.9656, 0.9775]** |
| False Positives (OOF) | 25 | **20** |
| Inference Load+Norm | 2.71s | 3.41s |
| Inference Blocking | 8.83s | 11.35s |
| Inference Features | 31.88s | **21.59s** |
| Inference Stage1+Group+Stage2 | 11.44s | 17.98s |
| Inference Write | 0.03s | 0.03s |
| **Total Inference Time (1 core)** | **54.90s** | **54.35s** |

---

## 3. Top 15 Stage-2 Features (Gain)

1. `logit_p1`: 50538.7
2. `p1_b_smooth_ratio`: 29433.9
3. `p1_a_smooth_ratio`: 18167.5
4. `p1_b_share`: 10224.1
5. `p1_a_share`: 8408.4
6. `p1`: 4143.7
7. `logit_a_diff_max`: 1782.1
8. `p1_b_diff_second`: 1062.2
9. `logit_b_diff_max`: 325.9
10. `p1_b_max`: 238.1
11. `p1_a_max`: 234.1
12. `p1_a_second_max`: 197.2
13. `p1_b_rank`: 182.9
14. `p1_b_second_max`: 108.8
15. `p1_a_diff_second`: 102.2

---

## 4. Remaining Error Analysis (10 Representative FPs & 10 FNs)

### False Positives (total FP=20)
- `p1=0.981 p2=0.995` | `A025265 'Oriel Imports Fasteners Pte Ltd' [,,,2013]` vs `B004876 'Oriel Imports Fasteners Pte Ltd' [SG,Singapore,,]`
- `p1=0.983 p2=0.990` | `A001905 'Hirayx Steel LTD' [GB,Birmingham,311 Works, Birmingham,09/01/1999]` vs `B048498 'HIRAYX STEEL LIMITED' [,,,]`
- `p1=0.993 p2=0.985` | `A038658 'Pelell Intl. Fasteners INC' [SG,,,04/09/2016]` vs `B010385 'Pelell International Fasteners Inc' [SG,,,]`
- `p1=0.881 p2=0.979` | `A049590 'Hirayx and Sons Steel Limited' [,Ahmedabad,,22/10/1999]` vs `B036925 'Bharavi Agro Limited' [IN,,335 Business Park, Ahmedabad,1999-10-22]`
- `p1=0.334 p2=0.910` | `A042739 'Oriel International Technologies LTD' [IN,Bengaluru,133 Phase II, Bengaluru,25/11/2016]` vs `B026128 'QUINEEN GROUP PACKAGING LIMITED' [IN,,133 Phase II, Bengaluru,]`
- `p1=0.501 p2=0.899` | `A047139 'Chandrika Agro Pte Limited' [SG,Singapore,,8 Feb 2011]` vs `B047095 'chandrika group ppolymers pte. ltd.' [SG,Singapore,41 Business Park, Singapore,]`
- `p1=0.796 p2=0.852` | `A033312 'Fulcrum Industries Corp' [US,Phoenix,49 Business Park, Phoenix,]` vs `B015345 'Yoravi International Enterprises CORPORATION' [,Phoenix,49 Business Park, Phoenix,14 Nov 1954]`
- `p1=0.126 p2=0.799` | `A013551 'Zephyr Exports Minerals BV' [NL,Rotterdam,284 Business Park, Rotterdam,07/05/2001]` vs `B018996 'Arard & Co Seeds B.V.' [NL,Rotterdam,284 Business Park, Rotterdam,]`
- `p1=0.148 p2=0.798` | `A026124 'Kritioss Bearings G.m.b.H.' [DE,,163 Export Promotion Zone, Stuttgart,9 Jul 2012]` vs `B018911 'Tejasan National Solutions GmbH' [DE,Stuttgart,163 Export Promotion Zone, Stuttgart,]`
- `p1=0.993 p2=0.792` | `A007525 'Varyer Pharmaceuticals Kabushiki Kaisha' [JP,,80 Chambers, Tokyo,]` vs `B034039 'ARYER PHARMA KK' [JP,Tokyo,,]`

### False Negatives in Blocked (total blocked FN=23, unblocked=49)
- `p1=0.000 p2=0.000` | `A001216 'Lintel Logistics Ltda' [BR,Sao Paulo,,]` vs `B046661 'Lintel Imports Infrastructure Ltda' [BR,,,1981]`
- `p1=0.000 p2=0.000` | `A020485 'Arell  vOerseas Minerals LLC' [AE,Abu Dhabi,98 Industrial Estate, Abu Dhabi,]` vs `B035910 '' [AE,Abu Dhabi,,08/16/2014]`
- `p1=0.000 p2=0.000` | `A026103 'Varuna Brothers Power PLC' [GB,,,1977-04-22]` vs `B023929 'Varan Group Holdings PLC' [GB,Birmingham,,]`
- `p1=0.000 p2=0.000` | `A006289 'Kritiith  Overseas Pigments Pte Ltd' [SG,Singapore,,2016]` vs `B025145 'Haloss International Ceramics Pte Ltd' [SG,Singapore,,06/16/2016]`
- `p1=0.000 p2=0.001` | `A022248 'Ulmuna Group Alloys Pte. Ltd.' [SG,Singapore,230 Export Promotion Zone, Singapore,05/03/2005]` vs `B030429 'Dhanavi Imporst Castings Pte. Ltd.' [SG,Singapore,,2005]`
- `p1=0.001 p2=0.002` | `A028737 'Lakshmi Industries Pte. Ltd.' [,Singapore,,]` vs `B047041 'Lakshmi nds Pte Ltd' [SG,Singapore,,]`
- `p1=0.001 p2=0.002` | `A041870 'Bharara & Sons Glass L.L.C.' [AE,Dubai,,1977]` vs `B047618 'XANOSS UNITED CAPITAL LLC.' [AE,Dubai,,19/06/1977]`
- `p1=0.003 p2=0.003` | `A007784 'Arura  Imports Finance Private Limited' [IN,,106 Export Promotion Zone, Bengaluru,08/18/2015]` vs `B045751 'Shantavi Solutions Pvt. Ltd.' [IN,Bengaluru,,2015]`
- `p1=0.021 p2=0.006` | `A042021 'Corith United Glass Pte. Ltd.' [SG,,109 Works, Singapore,1979-04-25]` vs `B039610 'Hiraith Brothers Technologies PTE. LTD.' [SG,Singapore,109 Works, Singapore,04/25/1979]`
- `p1=0.001 p2=0.011` | `A001335 'Faluna Brothers Electronics NV' [NL,Utrecht,,1959]` vs `B033798 'Ember & Co Capital N.V.' [NL,Utrecht,92 Works, Utrecht,1959-06-24]`

---

## 5. Format Check & Multiplicity Distribution

```text
OK: solvendo-problem-a\matches.csv is well-formed — 31,332 unique pairs.
```

| Matches per A-record | Predicted (`matches.csv`, 50,000 A-records) | Ground Truth (`sample_key.csv`, 2,500 A-records) |
|---|---|---|
| 0 matches | 19,937 (39.87%) | 920 (36.80%) |
| 1 match | 28,819 (57.64%) | 1,514 (60.56%) |
| 2 matches | 1,219 (2.44%) | 63 (2.52%) |
| 3+ matches | 25 (0.05%) | 3 (0.12%) |
