#!/usr/bin/env python3
"""Fast single-core inference entrypoint called by run.sh."""
from __future__ import annotations

import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[_var] = "1"

import csv
import sys
import time
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.blocking import generate_candidates
from src.features import extract_pairwise_features
from src.modeling import compute_competition_features, load_models
from src.normalize import load_and_normalize_pair


def main():
    if len(sys.argv) != 4:
        print("Usage: python3 predict.py <register_a.csv> <register_b.csv> <matches.csv>", file=sys.stderr)
        sys.exit(2)

    path_a, path_b, path_out = sys.argv[1], sys.argv[2], sys.argv[3]
    t0 = time.perf_counter()

    reg_a, reg_b = load_and_normalize_pair(path_a, path_b, keep_raw=False)
    t1 = time.perf_counter()

    blk = generate_candidates(reg_a, reg_b)
    t2 = time.perf_counter()

    X1 = extract_pairwise_features(reg_a, reg_b, blk)
    t3 = time.perf_counter()

    m1, m2, meta = load_models(BASE_DIR / "model")
    tau = float(meta["threshold"])

    n_s2 = 0
    if len(blk.a_idx) > 0:
        p1 = m1.predict(X1, num_threads=1).astype(np.float32)
        t4 = time.perf_counter()

        comp = compute_competition_features(p1, blk.a_idx, blk.b_idx)
        t5 = time.perf_counter()

        s2_mask = p1 >= 0.005
        s2_idx = np.flatnonzero(s2_mask)
        n_s2 = len(s2_idx)
        if n_s2 > 0:
            X2_sub = np.hstack([X1[s2_idx], comp[s2_idx]])
            p2_sub = m2.predict(X2_sub, num_threads=1).astype(np.float32)
            sel = s2_idx[p2_sub >= tau]
        else:
            sel = np.empty(0, dtype=np.int64)
        t6 = time.perf_counter()
    else:
        t4 = t5 = t6 = t3
        sel = np.empty(0, dtype=np.int64)

    a_ids = reg_a.record_ids
    b_ids = reg_b.record_ids
    with open(path_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for idx in sel.tolist():
            writer.writerow((a_ids[int(blk.a_idx[idx])], b_ids[int(blk.b_idx[idx])]))
    t7 = time.perf_counter()

    print(
        f"Timing (s): Load+Norm={t1-t0:.2f} | Blocking={blk.stats['blocking_time_s']:.2f} | "
        f"Stage0={blk.stats['stage0_time_s']:.2f} | Features={t3-t2:.2f} | "
        f"Stage1={t4-t3:.2f} | GroupStats={t5-t4:.2f} | Stage2={t6-t5:.2f} | "
        f"Write={t7-t6:.2f} | Total={t7-t0:.2f} | "
        f"Cands={blk.stats['n_raw']:,}->{blk.stats['n_stage0']:,}->{n_s2:,} | Pairs={len(sel):,}"
    )


if __name__ == "__main__":
    main()
