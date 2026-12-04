"""Multi-pass high-recall vectorized candidate generation with safe conflict pruning."""
from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from src.normalize import RegisterData


_VOWELS = frozenset("aeiouy")


def _phonetic_key(tok: str) -> str:
    """Lightweight consonant skeleton for first-token phonetic blocking."""
    if not tok:
        return ""
    out = [tok[0]]
    prev = tok[0]
    for ch in tok[1:]:
        if ch in _VOWELS or ch == prev:
            continue
        out.append(ch)
        prev = ch
        if len(out) >= 5:
            break
    return "".join(out)


def _sparse_pair_dots(
    X_a: csr_matrix,
    X_b: csr_matrix,
    a_idx: np.ndarray,
    b_idx: np.ndarray,
    chunk_size: int = 250_000,
) -> np.ndarray:
    n = len(a_idx)
    out = np.empty(n, dtype=np.float32)
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        prod = X_a[a_idx[s:e]].multiply(X_b[b_idx[s:e]])
        out[s:e] = np.asarray(prod.sum(axis=1), dtype=np.float32).ravel()
    return out


@dataclass
class BlockingResult:
    a_idx: np.ndarray  # int32, sorted by (a_idx, b_idx)
    b_idx: np.ndarray  # int32
    char_cos: np.ndarray  # float32
    word_cos: np.ndarray  # float32
    token_idf: Dict[str, float]
    # Dynamic frequency maps for metadata specificity features
    city_freq: Dict[str, int]
    city_year_freq: Dict[Tuple[str, int], int]
    fulldate_loc_freq: Dict[Tuple[str, int, int, int], int]
    addr_freq: Dict[Tuple[str, int, str], int]
    name_freq_a: Dict[str, int]
    name_freq_b: Dict[str, int]
    stats: Dict[str, float]


def generate_candidates(
    reg_a: RegisterData,
    reg_b: RegisterData,
    topk_tfidf: int = 10,
    min_char_cos: float = 0.30,
    batch_size: int = 2500,
) -> BlockingResult:
    """Run multi-pass blocking, prune obvious conflicts safely, and return candidate metadata."""
    t0 = time.perf_counter()

    all_cores = reg_a.core_name + reg_b.core_name
    n_total = len(all_cores)

    # Dynamic token IDF & metadata frequency maps across A + B
    df: Counter[str] = Counter()
    for toks in reg_a.tokens:
        if toks:
            df.update(set(toks))
    for toks in reg_b.tokens:
        if toks:
            df.update(set(toks))
    token_idf: Dict[str, float] = {
        tok: math.log((n_total + 1.0) / (cnt + 1.0)) + 1.0
        for tok, cnt in df.items()
    }

    city_freq: Counter[str] = Counter()
    city_year_freq: Counter[Tuple[str, int]] = Counter()
    fulldate_loc_freq: Counter[Tuple[str, int, int, int]] = Counter()
    addr_freq: Counter[Tuple[str, int, str]] = Counter()
    name_freq_a: Counter[str] = Counter(c for c in reg_a.core_name if c)
    name_freq_b: Counter[str] = Counter(c for c in reg_b.core_name if c)

    for reg in (reg_a, reg_b):
        for i in range(reg.n):
            c = reg.city_canon[i]
            y = reg.inc_year[i]
            j = reg.jur_inf[i]
            sn = reg.street_num[i]
            st = reg.street_type[i]
            fdk = reg.full_date_keys[i]
            if c:
                city_freq[c] += 1
                if y is not None:
                    city_year_freq[(c, y)] += 1
                if sn is not None and st:
                    addr_freq[(c, sn, st)] += 1
            if fdk:
                for (yy, mm, dd) in fdk:
                    if c:
                        fulldate_loc_freq[(c, yy, mm, dd)] += 1
                    if j:
                        fulldate_loc_freq[(j, yy, mm, dd)] += 1

    # Pass 1: Char (3, 4) TF-IDF top-K
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 4),
        sublinear_tf=True,
        min_df=2,
        max_df=0.05,
        dtype=np.float32,
    )
    X_char_all = char_vec.fit_transform(all_cores)
    X_char_a = X_char_all[: reg_a.n]
    X_char_b = X_char_all[reg_a.n :]
    X_char_b_T = X_char_b.T.tocsc()

    word_vec = TfidfVectorizer(
        analyzer="word",
        token_pattern=r"(?u)\b\w+\b",
        sublinear_tf=True,
        min_df=1,
        dtype=np.float32,
    )
    X_word_all = word_vec.fit_transform(all_cores)
    X_word_a = X_word_all[: reg_a.n]
    X_word_b = X_word_all[reg_a.n :]

    p1_a_chunks: List[np.ndarray] = []
    p1_b_chunks: List[np.ndarray] = []

    for start in range(0, reg_a.n, batch_size):
        end = min(start + batch_size, reg_a.n)
        sim = (X_char_a[start:end] @ X_char_b_T).tocsr()
        indptr = sim.indptr
        indices = sim.indices
        data = sim.data

        batch_a: List[np.ndarray] = []
        batch_b: List[np.ndarray] = []
        for local_i in range(end - start):
            row_start = indptr[local_i]
            row_end = indptr[local_i + 1]
            if row_start == row_end:
                continue
            row_idx = indices[row_start:row_end]
            row_val = data[row_start:row_end]
            mask = row_val >= min_char_cos
            if not np.any(mask):
                continue
            cand_idx = row_idx[mask]
            cand_val = row_val[mask]
            if len(cand_val) > topk_tfidf:
                top_pos = np.argpartition(cand_val, -topk_tfidf)[-topk_tfidf:]
                cand_idx = cand_idx[top_pos]
            batch_b.append(cand_idx.astype(np.int32, copy=False))
            batch_a.append(np.full(len(cand_idx), start + local_i, dtype=np.int32))

        if batch_a:
            p1_a_chunks.append(np.concatenate(batch_a))
            p1_b_chunks.append(np.concatenate(batch_b))

    t1 = time.perf_counter()

    # Pass 2 & Pass 3: Focused inverted indices on B (dropped redundant ft4_jur & jur_yr_ft2)
    idx_phon_jur: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    idx_ft4_global: Dict[str, List[int]] = defaultdict(list)
    idx_nospace: Dict[str, List[int]] = defaultdict(list)
    idx_rare_jur: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    idx_jur_date: Dict[Tuple[str, int, int, int], List[int]] = defaultdict(list)
    idx_city_date: Dict[Tuple[str, int, int, int], List[int]] = defaultdict(list)
    idx_exact_addr: Dict[Tuple[str, int, str], List[int]] = defaultdict(list)
    idx_jur_addr: Dict[Tuple[str, int, str], List[int]] = defaultdict(list)
    idx_city_snum: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    idx_city_yr: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    # Blank-name safety net indices
    idx_blank_city_yr: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    idx_blank_jur_yr_lf: Dict[Tuple[str, int, str], List[int]] = defaultdict(list)
    idx_blank_city_lf: Dict[Tuple[str, str], List[int]] = defaultdict(list)

    for bi in range(reg_b.n):
        ft = reg_b.first_token[bi]
        jur = reg_b.jur_inf[bi]
        yr = reg_b.inc_year[bi]
        city = reg_b.city_canon[bi]
        snum = reg_b.street_num[bi]
        stype = reg_b.street_type[bi]
        fdk = reg_b.full_date_keys[bi]
        lf = reg_b.legal_form[bi]

        if len(ft) >= 3:
            if jur:
                pk = _phonetic_key(ft)
                if len(pk) >= 2:
                    idx_phon_jur[(jur, pk)].append(bi)
            if len(ft) >= 4:
                idx_ft4_global[ft[:4]].append(bi)

        cns = reg_b.core_nospace[bi]
        if len(cns) >= 7:
            idx_nospace[cns[:7]].append(bi)

        toks = reg_b.tokens[bi]
        if toks and jur:
            rt = max(toks, key=lambda t: token_idf.get(t, 0.0))
            if len(rt) >= 3:
                idx_rare_jur[(jur, rt)].append(bi)

        if fdk:
            for yy, mm, dd in fdk:
                if jur:
                    idx_jur_date[(jur, yy, mm, dd)].append(bi)
                if city:
                    idx_city_date[(city, yy, mm, dd)].append(bi)

        if snum is not None:
            if city:
                idx_city_snum[(city, snum)].append(bi)
                if stype:
                    idx_exact_addr[(city, snum, stype)].append(bi)
            elif jur and stype:
                idx_jur_addr[(jur, snum, stype)].append(bi)

        if city and yr is not None:
            idx_city_yr[(city, yr)].append(bi)
            idx_blank_city_yr[(city, yr)].append(bi)
        if jur and yr is not None and lf != "NONE":
            idx_blank_jur_yr_lf[(jur, yr, lf)].append(bi)
        if city and lf != "NONE":
            idx_blank_city_lf[(city, lf)].append(bi)

    # Prune oversized buckets
    for d_map, lim in (
        (idx_phon_jur, 60),
        (idx_ft4_global, 30),
        (idx_nospace, 40),
        (idx_rare_jur, 20),
        (idx_jur_date, 80),
        (idx_city_date, 80),
        (idx_exact_addr, 40),
        (idx_jur_addr, 40),
        (idx_city_snum, 40),
        (idx_city_yr, 50),
        (idx_blank_city_yr, 150),
        (idx_blank_jur_yr_lf, 150),
        (idx_blank_city_lf, 150),
    ):
        for k in [k for k, v in d_map.items() if len(v) > lim]:
            del d_map[k]

    # Also track blank-name B records so A with non-blank name can still find blank-name B
    blank_b_by_city_yr: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    blank_b_by_jur_yr: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    blank_b_by_city: Dict[str, List[int]] = defaultdict(list)
    for bi in range(reg_b.n):
        if not reg_b.core_name[bi]:
            c = reg_b.city_canon[bi]
            j = reg_b.jur_inf[bi]
            y = reg_b.inc_year[bi]
            if c and y is not None:
                blank_b_by_city_yr[(c, y)].append(bi)
            if j and y is not None:
                blank_b_by_jur_yr[(j, y)].append(bi)
            if c:
                blank_b_by_city[c].append(bi)

    p23_a: List[int] = []
    p23_b: List[int] = []

    for ai in range(reg_a.n):
        matched_b: set[int] = set()
        ft = reg_a.first_token[ai]
        jur = reg_a.jur_inf[ai]
        yr = reg_a.inc_year[ai]
        city = reg_a.city_canon[ai]
        snum = reg_a.street_num[ai]
        stype = reg_a.street_type[ai]
        fdk = reg_a.full_date_keys[ai]
        lf = reg_a.legal_form[ai]
        is_blank = (reg_a.core_name[ai] == "")

        if len(ft) >= 3:
            if jur:
                pk = _phonetic_key(ft)
                if len(pk) >= 2:
                    b_list = idx_phon_jur.get((jur, pk))
                    if b_list:
                        matched_b.update(b_list)
            if len(ft) >= 4:
                b_list = idx_ft4_global.get(ft[:4])
                if b_list:
                    matched_b.update(b_list)

        cns = reg_a.core_nospace[ai]
        if len(cns) >= 7:
            b_list = idx_nospace.get(cns[:7])
            if b_list:
                matched_b.update(b_list)

        toks = reg_a.tokens[ai]
        if toks and jur:
            rt = max(toks, key=lambda t: token_idf.get(t, 0.0))
            if len(rt) >= 3:
                b_list = idx_rare_jur.get((jur, rt))
                if b_list:
                    matched_b.update(b_list)

        if fdk:
            for yy, mm, dd in fdk:
                if jur:
                    b_list = idx_jur_date.get((jur, yy, mm, dd))
                    if b_list:
                        matched_b.update(b_list)
                if city:
                    b_list = idx_city_date.get((city, yy, mm, dd))
                    if b_list:
                        matched_b.update(b_list)

        if snum is not None:
            if city:
                b_list = idx_city_snum.get((city, snum))
                if b_list:
                    matched_b.update(b_list)
                if stype:
                    b_list = idx_exact_addr.get((city, snum, stype))
                    if b_list:
                        matched_b.update(b_list)
            elif jur and stype:
                b_list = idx_jur_addr.get((jur, snum, stype))
                if b_list:
                    matched_b.update(b_list)

        if city and yr is not None:
            b_list = idx_city_yr.get((city, yr))
            if b_list:
                matched_b.update(b_list)

        # Blank-name safety net (both directions: blank A -> B, and A -> blank B)
        if is_blank:
            if city and yr is not None:
                b_list = idx_blank_city_yr.get((city, yr))
                if b_list:
                    matched_b.update(b_list)
            if jur and yr is not None and lf != "NONE":
                b_list = idx_blank_jur_yr_lf.get((jur, yr, lf))
                if b_list:
                    matched_b.update(b_list)
            if city and lf != "NONE":
                b_list = idx_blank_city_lf.get((city, lf))
                if b_list:
                    matched_b.update(b_list)
        else:
            if city and yr is not None:
                b_list = blank_b_by_city_yr.get((city, yr))
                if b_list:
                    matched_b.update(b_list)
            if jur and yr is not None:
                b_list = blank_b_by_jur_yr.get((jur, yr))
                if b_list:
                    matched_b.update(b_list)
            if city:
                b_list = blank_b_by_city.get(city)
                if b_list:
                    matched_b.update(b_list)

        if matched_b:
            p23_a.extend([ai] * len(matched_b))
            p23_b.extend(matched_b)

    t2 = time.perf_counter()

    all_a_parts = p1_a_chunks + ([np.array(p23_a, dtype=np.int32)] if p23_a else [])
    all_b_parts = p1_b_chunks + ([np.array(p23_b, dtype=np.int32)] if p23_b else [])

    if not all_a_parts:
        empty_i = np.empty(0, dtype=np.int32)
        empty_f = np.empty(0, dtype=np.float32)
        return BlockingResult(
            a_idx=empty_i,
            b_idx=empty_i,
            char_cos=empty_f,
            word_cos=empty_f,
            token_idf=token_idf,
            city_freq=dict(city_freq),
            city_year_freq=dict(city_year_freq),
            fulldate_loc_freq=dict(fulldate_loc_freq),
            addr_freq=dict(addr_freq),
            name_freq_a=dict(name_freq_a),
            name_freq_b=dict(name_freq_b),
            stats={"total_time_s": time.perf_counter() - t0, "n_candidates": 0, "avg_per_a": 0.0},
        )

    cat_a = np.concatenate(all_a_parts).astype(np.int64)
    cat_b = np.concatenate(all_b_parts).astype(np.int64)
    uniq = np.unique((cat_a << 32) | cat_b)
    a_idx = (uniq >> 32).astype(np.int32)
    b_idx = (uniq & 0xFFFFFFFF).astype(np.int32)

    # Compute TF-IDF cosines once here
    char_cos = _sparse_pair_dots(X_char_a, X_char_b, a_idx, b_idx)

    # Safe conflict pre-filter: drop explicit jur_raw conflict unless char_cos >= 0.65,
    # and drop |year_a - year_b| > 2 unless char_cos >= 0.70
    jraw_a = reg_a.jur_raw
    jraw_b = reg_b.jur_raw
    yr_a = reg_a.inc_year
    yr_b = reg_b.inc_year

    keep_mask = np.ones(len(a_idx), dtype=bool)
    a_list = a_idx.tolist()
    b_list = b_idx.tolist()
    cc_list = char_cos.tolist()
    for i in range(len(a_list)):
        ai = a_list[i]
        bi = b_list[i]
        cc = cc_list[i]
        ja, jb = jraw_a[ai], jraw_b[bi]
        if ja and jb and ja != jb and cc < 0.65:
            keep_mask[i] = False
            continue
        ya, yb = yr_a[ai], yr_b[bi]
        if ya is not None and yb is not None and abs(ya - yb) > 2 and cc < 0.70:
            keep_mask[i] = False

    a_idx = a_idx[keep_mask]
    b_idx = b_idx[keep_mask]
    char_cos = char_cos[keep_mask]
    word_cos = _sparse_pair_dots(X_word_a, X_word_b, a_idx, b_idx)

    t3 = time.perf_counter()
    stats = {
        "pass1_time_s": t1 - t0,
        "pass23_time_s": t2 - t1,
        "dedup_filter_time_s": t3 - t2,
        "total_time_s": t3 - t0,
        "n_candidates": int(len(a_idx)),
        "avg_per_a": float(len(a_idx)) / max(reg_a.n, 1),
    }
    return BlockingResult(
        a_idx=a_idx,
        b_idx=b_idx,
        char_cos=char_cos,
        word_cos=word_cos,
        token_idf=token_idf,
        city_freq=dict(city_freq),
        city_year_freq=dict(city_year_freq),
        fulldate_loc_freq=dict(fulldate_loc_freq),
        addr_freq=dict(addr_freq),
        name_freq_a=dict(name_freq_a),
        name_freq_b=dict(name_freq_b),
        stats=stats,
    )
