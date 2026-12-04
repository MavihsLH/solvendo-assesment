"""Two-stage LightGBM modeling with smoothed competition features and monotonicity."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np

from src.features import FEATURE_NAMES


COMP_FEATURE_NAMES: List[str] = [
    "p1",
    "logit_p1",
    "p1_a_max",
    "p1_a_second_max",
    "p1_a_diff_second",
    "p1_a_smooth_ratio",
    "p1_a_share",
    "logit_a_diff_max",
    "p1_a_rank",
    "p1_a_cnt_gt_05",
    "p1_b_max",
    "p1_b_second_max",
    "p1_b_diff_second",
    "p1_b_smooth_ratio",
    "p1_b_share",
    "logit_b_diff_max",
    "p1_b_rank",
    "p1_b_cnt_gt_05",
]

STAGE2_FEATURE_NAMES: List[str] = FEATURE_NAMES + COMP_FEATURE_NAMES


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc)).astype(np.float32)


def _group_stats(p1: np.ndarray, logit_p1: np.ndarray, group_ids: np.ndarray) -> np.ndarray:
    """Compute 8 smoothed competition features per group in pure NumPy."""
    n = len(p1)
    out = np.empty((n, 8), dtype=np.float32)
    if n == 0:
        return out

    order = np.lexsort((-p1, group_ids))
    g_s = group_ids[order]
    p_s = p1[order]
    lp_s = logit_p1[order]

    is_new = np.empty(n, dtype=bool)
    is_new[0] = True
    is_new[1:] = g_s[1:] != g_s[:-1]

    starts = np.flatnonzero(is_new)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n
    lengths = ends - starts

    max_vals = p_s[starts]
    max_logits = lp_s[starts]
    sec_idx = np.minimum(starts + 1, n - 1)
    sec_vals = np.where(lengths > 1, p_s[sec_idx], 0.0)
    sum_vals = np.add.reduceat(p_s.astype(np.float64), starts).astype(np.float32)
    cnt_gt_05 = np.add.reduceat((p_s > 0.5).astype(np.float32), starts)

    rep_max = np.repeat(max_vals, lengths)
    rep_lmax = np.repeat(max_logits, lengths)
    rep_sec = np.repeat(sec_vals, lengths)
    rep_sum = np.repeat(sum_vals, lengths)
    rep_starts = np.repeat(starts, lengths)
    rep_cnt = np.repeat(cnt_gt_05, lengths)

    ranks = (np.arange(n, dtype=np.float32) - rep_starts.astype(np.float32)) + 1.0

    out[order, 0] = rep_max
    out[order, 1] = rep_sec
    out[order, 2] = p_s - rep_sec
    out[order, 3] = p_s / (rep_max + 0.05)
    out[order, 4] = p_s / (rep_sum + 0.10)
    out[order, 5] = lp_s - rep_lmax
    out[order, 6] = ranks
    out[order, 7] = rep_cnt
    return out


def compute_competition_features(
    p1: np.ndarray,
    a_idx: np.ndarray,
    b_idx: np.ndarray,
) -> np.ndarray:
    """Return (N, 18) float32 array of Stage-1 score, logit, and smoothed A/B competition features."""
    n = len(p1)
    comp = np.empty((n, 18), dtype=np.float32)
    if n == 0:
        return comp
    lp1 = _logit(p1)
    comp[:, 0] = p1
    comp[:, 1] = lp1
    comp[:, 2:10] = _group_stats(p1, lp1, a_idx)
    comp[:, 10:18] = _group_stats(p1, lp1, b_idx)
    return comp


def stage1_params() -> Dict:
    return {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "learning_rate": 0.07,
        "num_leaves": 31,
        "min_child_samples": 30,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 1.0,
        "n_jobs": 1,
        "num_threads": 1,
        "deterministic": True,
        "force_row_wise": True,
        "verbose": -1,
        "seed": 42,
    }


def stage2_params() -> Dict:
    # Enforce monotonic +1 on p1 and logit_p1 (first two competition features)
    n_base = len(FEATURE_NAMES)
    mono = [0] * n_base + [1, 1] + [0] * (len(COMP_FEATURE_NAMES) - 2)
    return {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "learning_rate": 0.07,
        "max_depth": 4,
        "num_leaves": 15,
        "min_child_samples": 60,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.7,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "monotone_constraints": mono,
        "n_jobs": 1,
        "num_threads": 1,
        "deterministic": True,
        "force_row_wise": True,
        "verbose": -1,
        "seed": 42,
    }


def load_models(model_dir: Path) -> Tuple[lgb.Booster, lgb.Booster, Dict]:
    m1 = lgb.Booster(model_file=str(model_dir / "stage1.lgb"))
    m2 = lgb.Booster(model_file=str(model_dir / "stage2.lgb"))
    with open(model_dir / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    return m1, m2, meta
