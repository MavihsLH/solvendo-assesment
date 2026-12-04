"""Multi-pass high-recall vectorized candidate generation + fast Stage-0 pre-filter."""
from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from rapidfuzz.distance import JaroWinkler
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from src.normalize import RegisterData


_VOWELS = frozenset("aeiouy")

_COMPAT_LEGAL = {
    frozenset({"LTD", "PVT_LTD"}),
    frozenset({"LTD", "PTE_LTD"}),
    frozenset({"LTD", "CO_LTD"}),
    frozenset({"LTD", "PLC"}),
    frozenset({"PVT_LTD", "PTE_LTD"}),
    frozenset({"CORP", "INC"}),
    frozenset({"AG", "GMBH"}),
    frozenset({"BV", "NV"}),
}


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
    raw_a_idx: np.ndarray  # int32, before Stage-0 (for recall accounting)
    raw_b_idx: np.ndarray  # int32
    char_cos: np.ndarray  # float32 (post Stage-0)
    word_cos: np.ndarray  # float32 (post Stage-0)
    core_jw: np.ndarray  # float32 (post Stage-0)
    token_idf: Dict[str, float]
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
    topk_tfidf: int = 8,
    min_char_cos: float = 0.32,
    batch_size: int = 2500,
) -> BlockingResult:
    """Run streamlined multi-pass blocking, vectorized conflict pruning, and Stage-0 gate."""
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

    # Pass 2 & Pass 3: Streamlined inverted indices on B (removed rarest_jur & nospace7)
    idx_phon_jur: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    idx_ft4_global: Dict[str, List[int]] = defaultdict(list)
    idx_jur_date: Dict[Tuple[str, int, int, int], List[int]] = defaultdict(list)
    idx_city_date: Dict[Tuple[str, int, int, int], List[int]] = defaultdict(list)
    idx_exact_addr: Dict[Tuple[str, int, str], List[int]] = defaultdict(list)
    idx_jur_addr: Dict[Tuple[str, int, str], List[int]] = defaultdict(list)
    idx_city_snum: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    idx_city_yr: Dict[Tuple[str, int], List[int]] = defaultdict(list)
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

    for d_map, lim in (
        (idx_phon_jur, 35),
        (idx_ft4_global, 30),
        (idx_jur_date, 80),
        (idx_city_date, 80),
        (idx_exact_addr, 40),
        (idx_jur_addr, 40),
        (idx_city_snum, 40),
        (idx_city_yr, 30),
        (idx_blank_city_yr, 150),
        (idx_blank_jur_yr_lf, 150),
        (idx_blank_city_lf, 150),
    ):
        for k in [k for k, v in d_map.items() if len(v) > lim]:
            del d_map[k]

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
            raw_a_idx=empty_i,
            raw_b_idx=empty_i,
            char_cos=empty_f,
            word_cos=empty_f,
            core_jw=empty_f,
            token_idf=token_idf,
            city_freq=dict(city_freq),
            city_year_freq=dict(city_year_freq),
            fulldate_loc_freq=dict(fulldate_loc_freq),
            addr_freq=dict(addr_freq),
            name_freq_a=dict(name_freq_a),
            name_freq_b=dict(name_freq_b),
            stats={"blocking_time_s": time.perf_counter() - t0, "stage0_time_s": 0.0, "n_raw": 0, "n_stage0": 0},
        )

    cat_a = np.concatenate(all_a_parts).astype(np.int64)
    cat_b = np.concatenate(all_b_parts).astype(np.int64)
    uniq = np.unique((cat_a << 32) | cat_b)
    raw_a_idx = (uniq >> 32).astype(np.int32)
    raw_b_idx = (uniq & 0xFFFFFFFF).astype(np.int32)

    char_cos_raw = _sparse_pair_dots(X_char_a, X_char_b, raw_a_idx, raw_b_idx)

    # Vectorized conflict pre-filter
    jur_vocab: Dict[str, int] = {"": 0}
    def _j_id(j: str) -> int:
        if j not in jur_vocab:
            jur_vocab[j] = len(jur_vocab)
        return jur_vocab[j]

    jraw_a_arr = np.array([_j_id(j) for j in reg_a.jur_raw], dtype=np.int16)
    jraw_b_arr = np.array([_j_id(j) for j in reg_b.jur_raw], dtype=np.int16)
    yr_a_arr = np.array([-1 if y is None else y for y in reg_a.inc_year], dtype=np.int32)
    yr_b_arr = np.array([-1 if y is None else y for y in reg_b.inc_year], dtype=np.int32)

    ja = jraw_a_arr[raw_a_idx]
    jb = jraw_b_arr[raw_b_idx]
    ya = yr_a_arr[raw_a_idx]
    yb = yr_b_arr[raw_b_idx]

    conflict_mask = ((ja > 0) & (jb > 0) & (ja != jb) & (char_cos_raw < 0.65)) | (
        (ya >= 0) & (yb >= 0) & (np.abs(ya - yb) > 2) & (char_cos_raw < 0.70)
    )
    keep_raw = ~conflict_mask
    raw_a_idx = raw_a_idx[keep_raw]
    raw_b_idx = raw_b_idx[keep_raw]
    char_cos_raw = char_cos_raw[keep_raw]

    t3 = time.perf_counter()

    # Stage-0 cheap pre-filter before heavy features
    n_raw = len(raw_a_idx)
    core_jw_raw = np.zeros(n_raw, dtype=np.float32)
    s0_keep = np.zeros(n_raw, dtype=bool)

    _jw = JaroWinkler.normalized_similarity
    core_a_l = reg_a.core_name
    core_b_l = reg_b.core_name
    cc_a_l = reg_a.city_canon
    cc_b_l = reg_b.city_canon
    yr_a_l = reg_a.inc_year
    yr_b_l = reg_b.inc_year
    md_a_l = reg_a.inc_md
    md_b_l = reg_b.inc_md
    sn_a_l = reg_a.street_num
    sn_b_l = reg_b.street_num
    st_a_l = reg_a.street_type
    st_b_l = reg_b.street_type
    lf_a_l = reg_a.legal_form
    lf_b_l = reg_b.legal_form

    ra_list = raw_a_idx.tolist()
    rb_list = raw_b_idx.tolist()
    cc_list = char_cos_raw.tolist()

    for i in range(n_raw):
        ai = ra_list[i]
        bi = rb_list[i]
        ca = core_a_l[ai]
        cb = core_b_l[bi]

        if not ca or not cb:
            s0_keep[i] = True
            continue

        if ca == cb:
            core_jw_raw[i] = 1.0
            s0_keep[i] = True
            continue

        jw = _jw(ca, cb)
        core_jw_raw[i] = jw
        if jw >= 0.72 or cc_list[i] >= 0.32:
            s0_keep[i] = True
            continue

        # Check cheap structured rebrand signals
        ya_v = yr_a_l[ai]
        yb_v = yr_b_l[bi]
        same_yr = (ya_v is not None and ya_v == yb_v)
        if same_yr and (md_a_l[ai] & md_b_l[bi]):
            s0_keep[i] = True
            continue

        cca = cc_a_l[ai]
        ccb = cc_b_l[bi]
        same_city = (bool(cca) and cca == ccb)
        if same_city:
            sna = sn_a_l[ai]
            snb = sn_b_l[bi]
            if sna is not None and sna == snb:
                s0_keep[i] = True
                continue
            if same_yr:
                lfa = lf_a_l[ai]
                lfb = lf_b_l[bi]
                if lfa == "NONE" or lfb == "NONE" or lfa == lfb or frozenset({lfa, lfb}) in _COMPAT_LEGAL:
                    s0_keep[i] = True
                    continue

    a_idx = raw_a_idx[s0_keep]
    b_idx = raw_b_idx[s0_keep]
    char_cos = char_cos_raw[s0_keep]
    core_jw = core_jw_raw[s0_keep]
    word_cos = _sparse_pair_dots(X_word_a, X_word_b, a_idx, b_idx)

    t4 = time.perf_counter()

    stats = {
        "pass1_time_s": t1 - t0,
        "pass23_time_s": t2 - t1,
        "dedup_filter_time_s": t3 - t2,
        "blocking_time_s": t3 - t0,
        "stage0_time_s": t4 - t3,
        "n_raw": int(n_raw),
        "n_stage0": int(len(a_idx)),
        "avg_raw_per_a": float(n_raw) / max(reg_a.n, 1),
        "avg_stage0_per_a": float(len(a_idx)) / max(reg_a.n, 1),
    }
    return BlockingResult(
        a_idx=a_idx,
        b_idx=b_idx,
        raw_a_idx=raw_a_idx,
        raw_b_idx=raw_b_idx,
        char_cos=char_cos,
        word_cos=word_cos,
        core_jw=core_jw,
        token_idf=token_idf,
        city_freq=dict(city_freq),
        city_year_freq=dict(city_year_freq),
        fulldate_loc_freq=dict(fulldate_loc_freq),
        addr_freq=dict(addr_freq),
        name_freq_a=dict(name_freq_a),
        name_freq_b=dict(name_freq_b),
        stats=stats,
    )
