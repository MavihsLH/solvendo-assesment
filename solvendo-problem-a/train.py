#!/usr/bin/env python3
"""Offline training, 5-fold GroupKFold CV, bootstrap CI, error analysis, and model saving."""
from __future__ import annotations

import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[_var] = "1"

import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.model_selection import GroupKFold

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.blocking import generate_candidates
from src.features import FEATURE_NAMES, extract_pairwise_features
from src.modeling import (
    COMP_FEATURE_NAMES,
    STAGE2_FEATURE_NAMES,
    compute_competition_features,
    stage1_params,
    stage2_params,
)
from src.normalize import load_and_normalize_pair


def _find_best_f1(probs: np.ndarray, y: np.ndarray, total_gt_pos: int):
    best_tau = 0.5
    best_f1 = -1.0
    best_p = 0.0
    best_r = 0.0
    for tau in np.linspace(0.05, 0.95, 181):
        pred = probs >= tau
        tp = int(np.sum(pred & (y == 1)))
        fp = int(np.sum(pred & (y == 0)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / total_gt_pos if total_gt_pos > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_tau = float(tau)
            best_p = prec
            best_r = rec
    return best_tau, best_p, best_r, best_f1


def _bootstrap_ci(
    probs: np.ndarray,
    y: np.ndarray,
    a_idx_labeled: np.ndarray,
    labeled_a_ids: np.ndarray,
    gt_counts_by_a: dict[int, int],
    tau: float,
    n_boot: int = 1000,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    pred = probs >= tau

    # Pre-aggregate TP, FP, and GT per labeled A-record
    a_to_pos = {int(aid): idx for idx, aid in enumerate(labeled_a_ids)}
    n_a = len(labeled_a_ids)
    tp_per_a = np.zeros(n_a, dtype=np.float64)
    fp_per_a = np.zeros(n_a, dtype=np.float64)
    gt_per_a = np.zeros(n_a, dtype=np.float64)

    for idx, aid in enumerate(labeled_a_ids):
        gt_per_a[idx] = gt_counts_by_a.get(int(aid), 0)

    is_tp = pred & (y == 1)
    is_fp = pred & (y == 0)
    for i in range(len(a_idx_labeled)):
        pos = a_to_pos[int(a_idx_labeled[i])]
        if is_tp[i]:
            tp_per_a[pos] += 1.0
        elif is_fp[i]:
            fp_per_a[pos] += 1.0

    precs = np.empty(n_boot, dtype=np.float64)
    recs = np.empty(n_boot, dtype=np.float64)
    f1s = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        samp = rng.integers(0, n_a, size=n_a)
        tp_s = tp_per_a[samp].sum()
        fp_s = fp_per_a[samp].sum()
        gt_s = gt_per_a[samp].sum()
        p = tp_s / (tp_s + fp_s) if (tp_s + fp_s) > 0 else 0.0
        r = tp_s / gt_s if gt_s > 0 else 0.0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        precs[b] = p
        recs[b] = r
        f1s[b] = f

    return {
        "precision_ci": (float(np.percentile(precs, 2.5)), float(np.percentile(precs, 97.5))),
        "recall_ci": (float(np.percentile(recs, 2.5)), float(np.percentile(recs, 97.5))),
        "f1_ci": (float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))),
    }


def main():
    t_start = time.perf_counter()
    reg_a, reg_b = load_and_normalize_pair(
        str(BASE_DIR / "register_a.csv"),
        str(BASE_DIR / "register_b.csv"),
        keep_raw=True,
    )
    t_norm = time.perf_counter()
    print(f"[1/6] Load + Normalize: {t_norm - t_start:.2f}s")

    blk = generate_candidates(reg_a, reg_b)
    print(f"[2/6] Blocking: {blk.stats['blocking_time_s']:.2f}s (raw={blk.stats['n_raw']:,}) | "
          f"Stage0: {blk.stats['stage0_time_s']:.2f}s (survivors={blk.stats['n_stage0']:,}, avg={blk.stats['avg_stage0_per_a']:.2f})")

    # Load ground truth
    a_map = {rid: i for i, rid in enumerate(reg_a.record_ids)}
    b_map = {rid: i for i, rid in enumerate(reg_b.record_ids)}

    labeled_a_set = set()
    gt_pairs_packed = set()
    gt_counts_by_a = defaultdict(int)
    with open(BASE_DIR / "sample_key.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            aid_s = r["a_record_id"].strip()
            bid_s = r["b_record_id"].strip()
            ai = a_map[aid_s]
            labeled_a_set.add(ai)
            if bid_s:
                bi = b_map[bid_s]
                gt_pairs_packed.add((ai << 32) | bi)
                gt_counts_by_a[ai] += 1

    total_gt_pos = len(gt_pairs_packed)
    raw_packed = (blk.raw_a_idx.astype(np.int64) << 32) | blk.raw_b_idx.astype(np.int64)
    raw_tp = sum(1 for p in raw_packed.tolist() if int(p) in gt_pairs_packed)
    cand_packed = (blk.a_idx.astype(np.int64) << 32) | blk.b_idx.astype(np.int64)
    in_gt = np.array([int(p) in gt_pairs_packed for p in cand_packed.tolist()], dtype=np.int8)
    blocked_tp = int(in_gt.sum())
    print(f"      Blocking recall: {raw_tp}/{total_gt_pos} ({raw_tp / total_gt_pos * 100:.2f}%) | "
          f"Stage0 recall: {blocked_tp}/{total_gt_pos} ({blocked_tp / total_gt_pos * 100:.2f}%)")

    t_f0 = time.perf_counter()
    X_all = extract_pairwise_features(reg_a, reg_b, blk)
    t_f1 = time.perf_counter()
    print(f"[3/6] Feature extraction ({X_all.shape[0]:,} x {X_all.shape[1]}): {t_f1 - t_f0:.2f}s")

    # Subset to labeled A-records
    labeled_mask = np.array([int(ai) in labeled_a_set for ai in blk.a_idx.tolist()], dtype=bool)
    labeled_all_indices = np.flatnonzero(labeled_mask)
    X_lab = X_all[labeled_all_indices]
    y_lab = in_gt[labeled_all_indices].astype(np.float32)
    a_lab = blk.a_idx[labeled_all_indices]
    print(f"      Labeled candidate pairs: {len(y_lab):,} (positives: {int(y_lab.sum()):,})")

    # 5-fold GroupKFold Stage 1 (computing b-side competition features over ALL 50k x 50k candidates)
    gkf = GroupKFold(n_splits=5)
    oof_p1 = np.zeros(len(y_lab), dtype=np.float32)
    oof_comp = np.zeros((len(y_lab), len(COMP_FEATURE_NAMES)), dtype=np.float32)
    s1_best_iters = []
    p1_params = stage1_params()

    t_s1 = time.perf_counter()
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_lab, y_lab, groups=a_lab)):
        dtrain = lgb.Dataset(X_lab[tr_idx], label=y_lab[tr_idx], feature_name=FEATURE_NAMES)
        dval = lgb.Dataset(X_lab[va_idx], label=y_lab[va_idx], feature_name=FEATURE_NAMES, reference=dtrain)
        model1 = lgb.train(
            p1_params,
            dtrain,
            num_boost_round=1500,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        s1_best_iters.append(model1.best_iteration)

        # Score ALL 50k x 50k candidates so B-side competition features match inference scale
        p1_all = model1.predict(X_all, num_iteration=model1.best_iteration, num_threads=1).astype(np.float32)
        comp_all = compute_competition_features(p1_all, blk.a_idx, blk.b_idx)

        va_global_idx = labeled_all_indices[va_idx]
        oof_p1[va_idx] = p1_all[va_global_idx]
        oof_comp[va_idx] = comp_all[va_global_idx]
        print(f"      Stage-1 Fold {fold}: best_iter={model1.best_iteration}")

    print(f"[4/6] Stage-1 5-fold CV done in {time.perf_counter() - t_s1:.2f}s (mean best_iter={np.mean(s1_best_iters):.1f})")

    # 5-fold GroupKFold Stage 2 (pruned to p1 >= 0.005 for parity with inference)
    s2_gate = oof_p1 >= 0.005
    dropped_pos = int(np.sum((~s2_gate) & (y_lab == 1)))
    print(f"      Stage-2 gate (p1 >= 0.005): {int(s2_gate.sum()):,}/{len(y_lab):,} pairs kept (positives below gate: {dropped_pos})")

    X2_lab = np.hstack([X_lab, oof_comp])
    oof_p2 = np.zeros(len(y_lab), dtype=np.float32)
    s2_best_iters = []
    p2_params = stage2_params()

    t_s2 = time.perf_counter()
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X2_lab, y_lab, groups=a_lab)):
        tr_sub = tr_idx[s2_gate[tr_idx]]
        va_sub = va_idx[s2_gate[va_idx]]
        dtrain = lgb.Dataset(X2_lab[tr_sub], label=y_lab[tr_sub], feature_name=STAGE2_FEATURE_NAMES)
        dval = lgb.Dataset(X2_lab[va_sub], label=y_lab[va_sub], feature_name=STAGE2_FEATURE_NAMES, reference=dtrain)
        model2 = lgb.train(
            p2_params,
            dtrain,
            num_boost_round=1500,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        s2_best_iters.append(model2.best_iteration)
        oof_p2[va_sub] = model2.predict(X2_lab[va_sub], num_iteration=model2.best_iteration, num_threads=1).astype(np.float32)
        print(f"      Stage-2 Fold {fold}: best_iter={model2.best_iteration}")

    print(f"[5/6] Stage-2 5-fold CV done in {time.perf_counter() - t_s2:.2f}s (mean best_iter={np.mean(s2_best_iters):.1f})")

    # Evaluation (end-to-end denominator = ALL 1,649 GT positives)
    tau1, p1, r1, f1_1 = _find_best_f1(oof_p1, y_lab, total_gt_pos)
    tau2, p2, r2, f1_2 = _find_best_f1(oof_p2, y_lab, total_gt_pos)
    print("\n" + "=" * 72)
    print("END-TO-END OOF EVALUATION (Recall denominator = all 1,649 GT positives)")
    print("=" * 72)
    print(f"Stage-1 OOF (tau={tau1:.3f}): P={p1:.4f}, R={r1:.4f}, F1={f1_1:.4f}")
    print(f"Stage-2 OOF (tau={tau2:.3f}): P={p2:.4f}, R={r2:.4f}, F1={f1_2:.4f}")

    labeled_a_ids = np.array(sorted(labeled_a_set), dtype=np.int32)
    ci = _bootstrap_ci(oof_p2, y_lab, a_lab, labeled_a_ids, gt_counts_by_a, tau2, n_boot=1000)
    print(f"Bootstrap 95% CI (Stage-2): "
          f"P=[{ci['precision_ci'][0]:.4f}, {ci['precision_ci'][1]:.4f}], "
          f"R=[{ci['recall_ci'][0]:.4f}, {ci['recall_ci'][1]:.4f}], "
          f"F1=[{ci['f1_ci'][0]:.4f}, {ci['f1_ci'][1]:.4f}]")

    # Train final Stage-1 and Stage-2 models on all 2,500 labeled A-records
    final_s1_rounds = max(10, int(round(np.mean(s1_best_iters))))
    final_s2_rounds = max(10, int(round(np.mean(s2_best_iters))))
    final_m1 = lgb.train(
        p1_params,
        lgb.Dataset(X_lab, label=y_lab, feature_name=FEATURE_NAMES),
        num_boost_round=final_s1_rounds,
    )
    final_m2 = lgb.train(
        p2_params,
        lgb.Dataset(X2_lab[s2_gate], label=y_lab[s2_gate], feature_name=STAGE2_FEATURE_NAMES),
        num_boost_round=final_s2_rounds,
    )

    model_dir = BASE_DIR / "model"
    model_dir.mkdir(exist_ok=True)
    final_m1.save_model(str(model_dir / "stage1.lgb"))
    final_m2.save_model(str(model_dir / "stage2.lgb"))
    meta = {
        "feature_names_stage1": FEATURE_NAMES,
        "feature_names_stage2": STAGE2_FEATURE_NAMES,
        "threshold": tau2,
        "cv_metrics": {
            "blocking_recall": blocked_tp / total_gt_pos,
            "stage1": {"tau": tau1, "precision": p1, "recall": r1, "f1": f1_1},
            "stage2": {"tau": tau2, "precision": p2, "recall": r2, "f1": f1_2},
            "bootstrap_95_ci": ci,
        },
        "final_rounds": {"stage1": final_s1_rounds, "stage2": final_s2_rounds},
    }
    with open(model_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[6/6] Saved models to {model_dir}")

    # Top 15 feature importances (Stage 2 gain)
    gains = final_m2.feature_importance(importance_type="gain")
    feat_imp = sorted(zip(STAGE2_FEATURE_NAMES, gains), key=lambda x: -x[1])
    print("\n" + "=" * 72)
    print("TOP 15 FEATURES (Stage-2 Gain)")
    print("=" * 72)
    for name, g in feat_imp[:15]:
        print(f"  {name:28s}: {g:12.1f}")

    # Error analysis: 15 FPs and 15 FNs
    pred_pos = oof_p2 >= tau2
    fp_indices = np.flatnonzero(pred_pos & (y_lab == 0))
    fn_indices = np.flatnonzero((~pred_pos) & (y_lab == 1))

    fp_sorted = fp_indices[np.argsort(-oof_p2[fp_indices])]
    fn_sorted = fn_indices[np.argsort(oof_p2[fn_indices])]

    print("\n" + "=" * 72)
    print(f"ERROR ANALYSIS: 15 REPRESENTATIVE FALSE POSITIVES (total FP={len(fp_indices)})")
    print("=" * 72)
    for idx in fp_sorted[:15]:
        gi = labeled_all_indices[idx]
        ai, bi = int(blk.a_idx[gi]), int(blk.b_idx[gi])
        ra, rb = reg_a.raw_rows[ai], reg_b.raw_rows[bi]
        print(f"  p1={oof_p1[idx]:.3f} p2={oof_p2[idx]:.3f} | A: {ra['record_id']} {ra['name']!r} [{ra['jurisdiction']},{ra['city']},{ra['address_line']},{ra['incorporated']}]")
        print(f"                      | B: {rb['record_id']} {rb['name']!r} [{rb['jurisdiction']},{rb['city']},{rb['address_line']},{rb['incorporated']}]")

    print("\n" + "=" * 72)
    print(f"ERROR ANALYSIS: 15 REPRESENTATIVE FALSE NEGATIVES IN BLOCKED (total blocked FN={len(fn_indices)}, unblocked={total_gt_pos - blocked_tp})")
    print("=" * 72)
    for idx in fn_sorted[:15]:
        gi = labeled_all_indices[idx]
        ai, bi = int(blk.a_idx[gi]), int(blk.b_idx[gi])
        ra, rb = reg_a.raw_rows[ai], reg_b.raw_rows[bi]
        print(f"  p1={oof_p1[idx]:.3f} p2={oof_p2[idx]:.3f} | A: {ra['record_id']} {ra['name']!r} [{ra['jurisdiction']},{ra['city']},{ra['address_line']},{ra['incorporated']}]")
        print(f"                      | B: {rb['record_id']} {rb['name']!r} [{rb['jurisdiction']},{rb['city']},{rb['address_line']},{rb['incorporated']}]")


if __name__ == "__main__":
    main()
