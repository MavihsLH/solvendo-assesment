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

    if len(blk.a_idx) > 0:
        p1 = m1.predict(X1, num_threads=1).astype(np.float32)
        comp = compute_competition_features(p1, blk.a_idx, blk.b_idx)
        X2 = np.hstack([X1, comp])
        p2 = m2.predict(X2, num_threads=1).astype(np.float32)
        sel = np.flatnonzero(p2 >= tau)
    else:
        sel = np.empty(0, dtype=np.int64)
    t4 = time.perf_counter()

    # Write headerless UTF-8 CSV of unique (a_record_id, b_record_id) pairs
    # blk.a_idx, blk.b_idx are already deduplicated and sorted by (a_idx, b_idx)
    a_ids = reg_a.record_ids
    b_ids = reg_b.record_ids
    with open(path_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for idx in sel.tolist():
            writer.writerow((a_ids[int(blk.a_idx[idx])], b_ids[int(blk.b_idx[idx])]))
    t5 = time.perf_counter()

    print(
        f"Timing (s): Load+Norm={t1-t0:.2f} | Blocking={t2-t1:.2f} | "
        f"Features={t3-t2:.2f} | Stage1+Group+Stage2={t4-t3:.2f} | "
        f"Write={t5-t4:.2f} | Total={t5-t0:.2f} | Pairs={len(sel):,}"
    )


if __name__ == "__main__":
    main()
