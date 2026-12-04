"""Fast C-backed pairwise + metadata specificity feature extraction."""
from __future__ import annotations

import math
from typing import List

import numpy as np
from rapidfuzz import fuzz
from rapidfuzz.distance import DamerauLevenshtein, JaroWinkler

from src.blocking import BlockingResult
from src.normalize import RegisterData


FEATURE_NAMES: List[str] = [
    "tfidf_char_cos",
    "tfidf_word_cos",
    "core_ratio",
    "core_token_sort",
    "core_token_set",
    "core_partial",
    "core_jw",
    "core_dl",
    "nospace_ratio",
    "nospace_dl",
    "first_tok_exact",
    "first_tok_jw",
    "first_tok_dl",
    "idf_jaccard",
    "non_first_tok_overlap",
    "non_first_tok_mismatch_cnt",
    "len_diff",
    "len_ratio",
    "token_count_diff",
    "jur_raw_state",
    "jur_inf_state",
    "legal_form_state",
    "city_state",
    "city_sim",
    "street_num_state",
    "addr_sim",
    "year_state",
    "year_abs_diff",
    "full_date_state",
    "both_present_field_count",
    "structured_conflict_count",
    # V2 Specificity, missing-name, truncation, and exact-address features
    "log_city_freq",
    "log_city_year_freq",
    "log_fulldate_loc_freq",
    "log_addr_freq",
    "log_name_freq_a",
    "log_name_freq_b",
    "either_name_missing",
    "is_prefix_truncation",
    "addr_exact_match",
]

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


def extract_pairwise_features(
    reg_a: RegisterData,
    reg_b: RegisterData,
    blk: BlockingResult,
) -> np.ndarray:
    """Compute float32 feature matrix (N, len(FEATURE_NAMES)) for all candidate pairs."""
    a_idx = blk.a_idx
    b_idx = blk.b_idx
    n = len(a_idx)
    X = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)
    if n == 0:
        return X

    # Already computed in BlockingResult
    X[:, 0] = blk.char_cos
    X[:, 1] = blk.word_cos

    # Precompute per-row structures once (O(50k) instead of O(1.2M))
    _idf_get = blk.token_idf.get
    tok_sets_a = [set(t) for t in reg_a.tokens]
    tok_sets_b = [set(t) for t in reg_b.tokens]
    log_nf_a = [math.log1p(blk.name_freq_a.get(c, 0)) if c else 0.0 for c in reg_a.core_name]
    log_nf_b = [math.log1p(blk.name_freq_b.get(c, 0)) if c else 0.0 for c in reg_b.core_name]

    city_freq_get = blk.city_freq.get
    cy_freq_get = blk.city_year_freq.get
    fd_freq_get = blk.fulldate_loc_freq.get
    addr_freq_get = blk.addr_freq.get

    _ratio = fuzz.ratio
    _tsort = fuzz.token_sort_ratio
    _tset = fuzz.token_set_ratio
    _partial = fuzz.partial_ratio
    _jw = JaroWinkler.normalized_similarity
    _dl = DamerauLevenshtein.normalized_similarity

    core_a_l = reg_a.core_name
    core_b_l = reg_b.core_name
    ns_a_l = reg_a.core_nospace
    ns_b_l = reg_b.core_nospace
    toks_a_l = reg_a.tokens
    toks_b_l = reg_b.tokens
    ft_a_l = reg_a.first_token
    ft_b_l = reg_b.first_token
    lf_a_l = reg_a.legal_form
    lf_b_l = reg_b.legal_form
    jraw_a_l = reg_a.jur_raw
    jraw_b_l = reg_b.jur_raw
    jinf_a_l = reg_a.jur_inf
    jinf_b_l = reg_b.jur_inf
    cn_a_l = reg_a.city_norm
    cn_b_l = reg_b.city_norm
    cc_a_l = reg_a.city_canon
    cc_b_l = reg_b.city_canon
    cab_a_l = reg_a.city_is_abbrev
    cab_b_l = reg_b.city_is_abbrev
    snum_a_l = reg_a.street_num
    snum_b_l = reg_b.street_num
    stype_a_l = reg_a.street_type
    stype_b_l = reg_b.street_type
    addr_a_l = reg_a.addr_clean
    addr_b_l = reg_b.addr_clean
    yr_a_l = reg_a.inc_year
    yr_b_l = reg_b.inc_year
    md_a_l = reg_a.inc_md
    md_b_l = reg_b.inc_md

    a_list = a_idx.tolist()
    b_list = b_idx.tolist()

    c0 = X[:, 0]
    (
        c2, c3, c4, c5, c6, c7, c8, c9,
        c10, c11, c12, c13, c14, c15, c16, c17, c18,
        c19, c20, c21, c22, c23, c24, c25, c26, c27, c28, c29, c30,
        c31, c32, c33, c34, c35, c36, c37, c38, c39,
    ) = (X[:, j] for j in range(2, 40))

    _log1p = math.log1p

    for i in range(n):
        ai = a_list[i]
        bi = b_list[i]

        c35[i] = log_nf_a[ai]
        c36[i] = log_nf_b[bi]

        ca = core_a_l[ai]
        cb = core_b_l[bi]
        if ca and cb:
            if ca == cb:
                c2[i] = 1.0
                c3[i] = 1.0
                c4[i] = 1.0
                c5[i] = 1.0
                c6[i] = 1.0
                c7[i] = 1.0
                c8[i] = 1.0
                c9[i] = 1.0
                c10[i] = 1.0
                c11[i] = 1.0
                c12[i] = 1.0
                c13[i] = 1.0
                c14[i] = 1.0
                c17[i] = 1.0
            else:
                jw_val = _jw(ca, cb)
                c6[i] = jw_val
                la = len(ca)
                lb = len(cb)
                c16[i] = float(abs(la - lb))
                c17[i] = float(min(la, lb)) / float(max(la, lb))

                ta = toks_a_l[ai]
                tb = toks_b_l[bi]
                c18[i] = float(abs(len(ta) - len(tb)))

                # Prefix truncation check
                if la >= 6 and lb >= 6:
                    if la <= lb:
                        shorter, longer = ca, cb
                    else:
                        shorter, longer = cb, ca
                    if longer.startswith(shorter) or _ratio(longer[: len(shorter)], shorter) >= 92.0:
                        c38[i] = 1.0

                fta = ft_a_l[ai]
                ftb = ft_b_l[bi]
                if fta == ftb:
                    c10[i] = 1.0
                    c11[i] = 1.0
                    c12[i] = 1.0
                else:
                    c11[i] = _jw(fta, ftb)
                    if jw_val >= 0.65:
                        c12[i] = _dl(fta, ftb)

                if jw_val >= 0.55 or c0[i] >= 0.25:
                    c2[i] = _ratio(ca, cb) * 0.01
                    c3[i] = _tsort(ca, cb) * 0.01
                    c4[i] = _tset(ca, cb) * 0.01
                    c5[i] = _partial(ca, cb) * 0.01
                    nsa = ns_a_l[ai]
                    nsb = ns_b_l[bi]
                    c8[i] = _ratio(nsa, nsb) * 0.01
                    if jw_val >= 0.65:
                        c7[i] = _dl(ca, cb)
                        c9[i] = _dl(nsa, nsb)

                    # Soft IDF-weighted token Jaccard (>=0.82)
                    set_a = tok_sets_a[ai]
                    set_b = tok_sets_b[bi]
                    common = set_a & set_b
                    rem_a = set_a - common
                    rem_b = set_b - common
                    inter_w = sum(_idf_get(t, 1.0) for t in common)
                    union_w = inter_w + sum(_idf_get(t, 1.0) for t in rem_a) + sum(_idf_get(t, 1.0) for t in rem_b)

                    if rem_a and rem_b:
                        used_b = set()
                        for t1 in rem_a:
                            best_sim = 0.0
                            best_t2 = None
                            for t2 in rem_b:
                                if t2 in used_b:
                                    continue
                                s = _jw(t1, t2)
                                if s >= 0.82 and s > best_sim:
                                    best_sim = s
                                    best_t2 = t2
                            if best_t2 is not None:
                                used_b.add(best_t2)
                                w_avg = 0.5 * (_idf_get(t1, 1.0) + _idf_get(best_t2, 1.0))
                                inter_w += best_sim * w_avg
                                union_w -= w_avg
                    c13[i] = inter_w / union_w if union_w > 0.0 else 0.0

                    # Non-first token overlap & high-IDF mismatch count
                    nfa = ta[1:]
                    nfb = tb[1:]
                    if nfa or nfb:
                        if not nfa or not nfb:
                            c14[i] = 0.0
                            rem_nf = nfa if nfa else nfb
                            c15[i] = float(sum(1 for t in rem_nf if _idf_get(t, 1.0) >= 3.5))
                        else:
                            matched_a = 0
                            matched_b = set()
                            mismatch_cnt = 0
                            for t1 in nfa:
                                hit = False
                                for j2, t2 in enumerate(nfb):
                                    if t1 == t2 or _jw(t1, t2) >= 0.78:
                                        hit = True
                                        matched_b.add(j2)
                                        break
                                if hit:
                                    matched_a += 1
                                elif _idf_get(t1, 1.0) >= 3.5:
                                    mismatch_cnt += 1
                            for j2, t2 in enumerate(nfb):
                                if j2 not in matched_b and _idf_get(t2, 1.0) >= 3.5:
                                    mismatch_cnt += 1
                            c14[i] = float(matched_a + len(matched_b)) / float(len(nfa) + len(nfb))
                            c15[i] = float(mismatch_cnt)
        else:
            c37[i] = 1.0  # either_name_missing
            c16[i] = float(abs(len(ca) - len(cb)))

        # Structured attributes + metadata specificity
        conflicts = 0
        both_cnt = 0

        jra, jrb = jraw_a_l[ai], jraw_b_l[bi]
        if jra and jrb:
            both_cnt += 1
            c19[i] = 1.0 if jra == jrb else -1.0

        jia, jib = jinf_a_l[ai], jinf_b_l[bi]
        if jia and jib:
            if jia == jib:
                c20[i] = 1.0
            else:
                c20[i] = -1.0
                conflicts += 1

        lfa, lfb = lf_a_l[ai], lf_b_l[bi]
        if lfa != "NONE" and lfb != "NONE":
            if lfa == lfb:
                c21[i] = 1.0
            elif frozenset({lfa, lfb}) in _COMPAT_LEGAL:
                c21[i] = 0.5
            else:
                c21[i] = -1.0

        cca, ccb = cc_a_l[ai], cc_b_l[bi]
        if cca and ccb:
            both_cnt += 1
            if cca == ccb:
                c22[i] = 0.75 if (cab_a_l[ai] or cab_b_l[bi]) else 1.0
                c31[i] = _log1p(city_freq_get(cca, 0))
            else:
                c22[i] = -1.0
                c31[i] = -1.0
                conflicts += 1
            c23[i] = _jw(cn_a_l[ai], cn_b_l[bi])
        else:
            c23[i] = -1.0
            c31[i] = -1.0

        sna, snb = snum_a_l[ai], snum_b_l[bi]
        sta, stb = stype_a_l[ai], stype_b_l[bi]
        if sna is not None and snb is not None:
            if sna == snb:
                c24[i] = 1.0
                if cca and cca == ccb and sta and sta == stb:
                    c39[i] = 1.0
                    c34[i] = _log1p(addr_freq_get((cca, sna, sta), 0))
                else:
                    c34[i] = -1.0
            else:
                c24[i] = -1.0
                c34[i] = -1.0
                if cca and cca == ccb:
                    c39[i] = -1.0
                conflicts += 1
        else:
            c34[i] = -1.0

        aa, ab = addr_a_l[ai], addr_b_l[bi]
        if aa and ab:
            both_cnt += 1
            c25[i] = _tsort(aa, ab) * 0.01
        else:
            c25[i] = -1.0

        ya, yb = yr_a_l[ai], yr_b_l[bi]
        if ya is not None and yb is not None:
            both_cnt += 1
            if ya == yb:
                c26[i] = 1.0
                c27[i] = 0.0
                if cca and cca == ccb:
                    c32[i] = _log1p(cy_freq_get((cca, ya), 0))
                else:
                    c32[i] = -1.0
            else:
                c26[i] = -1.0
                c27[i] = float(abs(ya - yb))
                c32[i] = -1.0
                conflicts += 1
        else:
            c27[i] = -1.0
            c32[i] = -1.0

        mda, mdb = md_a_l[ai], md_b_l[bi]
        if ya is not None and yb is not None and mda and mdb:
            inter_md = mda & mdb
            if ya == yb and inter_md:
                c28[i] = 1.0
                min_fd = 1_000_000_000
                for mm, dd in inter_md:
                    if cca and cca == ccb:
                        cnt_c = fd_freq_get((cca, ya, mm, dd), 0)
                        if cnt_c > 0 and cnt_c < min_fd:
                            min_fd = cnt_c
                    if jia and jia == jib:
                        cnt_j = fd_freq_get((jia, ya, mm, dd), 0)
                        if cnt_j > 0 and cnt_j < min_fd:
                            min_fd = cnt_j
                c33[i] = _log1p(min_fd) if min_fd < 1_000_000_000 else -1.0
            else:
                c28[i] = -1.0
                c33[i] = -1.0
                conflicts += 1
        else:
            c33[i] = -1.0

        c29[i] = float(both_cnt)
        c30[i] = float(conflicts)

    return X
