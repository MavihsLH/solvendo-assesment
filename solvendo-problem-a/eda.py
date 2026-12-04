#!/usr/bin/env python3
"""Phase 1: Full-dataset EDA for Solvendo Problem A."""
import csv
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from rapidfuzz.distance import JaroWinkler, Levenshtein


ADDR_KEYWORDS = {
    "compound", "tower", "estate", "park", "centre", "center", "house",
    "works", "phase", "chambers", "zone", "road", "street", "avenue", "plaza",
    "industrial", "business", "trade", "commerce", "complex", "annex", "block",
    "floor", "suite", "building", "bldg", "rd", "st", "ave", "blvd", "lane",
    "drive", "way", "court", "square", "sector", "plot", "unit", "no",
}

DATE_PATTERNS = [
    ("YYYY-MM-DD", re.compile(r"^\d{4}-\d{2}-\d{2}$")),
    ("DD/MM/YYYY_or_MM/DD/YYYY", re.compile(r"^\d{1,2}/\d{1,2}/\d{4}$")),
    ("D_Mon_YYYY", re.compile(r"^\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}$")),
    ("Mon_D_YYYY", re.compile(r"^[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}$")),
    ("YYYY", re.compile(r"^\d{4}$")),
]

MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}


def load_csv(path: Path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    return rows


def looks_like_address(val: str) -> bool:
    if not val:
        return False
    if any(c.isdigit() for c in val) or "," in val:
        return True
    tokens = set(re.findall(r"[a-z]+", val.lower()))
    return bool(tokens & ADDR_KEYWORDS)


def classify_date_format(s: str) -> str:
    s = s.strip()
    if not s:
        return "EMPTY"
    for name, pat in DATE_PATTERNS:
        if pat.match(s):
            return name
    return f"OTHER({s})"


def parse_date(s: str):
    s = s.strip()
    if not s:
        return None, frozenset()
    if re.match(r"^\d{4}$", s):
        return int(s), frozenset()
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", s)
    if m:
        return int(m.group(1)), frozenset({(int(m.group(2)), int(m.group(3)))})
    m = re.match(r"^(\d{1,2})/(\d{1,2})/(\d{4})$", s)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        cands = set()
        if 1 <= a <= 12 and 1 <= b <= 31:
            cands.add((a, b))
        if 1 <= b <= 12 and 1 <= a <= 31:
            cands.add((b, a))
        return y, frozenset(cands)
    m = re.match(r"^(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})$", s)
    if m:
        d, mon_s, y = int(m.group(1)), m.group(2).lower(), int(m.group(3))
        if mon_s in MONTH_MAP:
            return y, frozenset({(MONTH_MAP[mon_s], d)})
    m = re.match(r"^([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})$", s)
    if m:
        mon_s, d, y = m.group(1).lower(), int(m.group(2)), int(m.group(3))
        if mon_s in MONTH_MAP:
            return y, frozenset({(MONTH_MAP[mon_s], d)})
    return None, frozenset()


def main():
    base = Path(__file__).resolve().parent
    rows_a = load_csv(base / "register_a.csv")
    rows_b = load_csv(base / "register_b.csv")
    key_rows = load_csv(base / "sample_key.csv")

    map_a = {r["record_id"]: r for r in rows_a}
    map_b = {r["record_id"]: r for r in rows_b}

    print("=" * 72)
    print("1. ROW COUNTS")
    print("=" * 72)
    print(f"register_a.csv : {len(rows_a):,}")
    print(f"register_b.csv : {len(rows_b):,}")
    print(f"sample_key.csv : {len(key_rows):,}")

    print("\n" + "=" * 72)
    print("2. SAMPLE_KEY MULTIPLICITY")
    print("=" * 72)
    a_to_b = defaultdict(list)
    b_to_a = defaultdict(list)
    for r in key_rows:
        aid = r["a_record_id"].strip()
        bid = r["b_record_id"].strip()
        if bid:
            a_to_b[aid].append(bid)
            b_to_a[bid].append(aid)
        else:
            a_to_b.setdefault(aid, [])

    mult_counts = Counter()
    for aid, bids in a_to_b.items():
        n = len(bids)
        mult_counts[n if n < 3 else "3+"] += 1

    print(f"Unique a_record_id in sample_key: {len(a_to_b):,}")
    print(f"Total positive (a, b) pairs     : {sum(len(v) for v in a_to_b.values()):,}")
    for k in [0, 1, 2, "3+"]:
        print(f"  A-records with {k} matches: {mult_counts[k]:,}")

    b_mult = Counter(len(v) for v in b_to_a.values())
    print(f"Unique b_record_id matched      : {len(b_to_a):,}")
    print(f"B-record multiplicity dist      : {dict(sorted(b_mult.items()))}")

    print("\n" + "=" * 72)
    print("3. MISSINGNESS RATES PER COLUMN")
    print("=" * 72)
    cols = list(rows_a[0].keys())
    for col in cols:
        miss_a = sum(1 for r in rows_a if not r[col].strip()) / len(rows_a) * 100
        miss_b = sum(1 for r in rows_b if not r[col].strip()) / len(rows_b) * 100
        print(f"  {col:14s}: A={miss_a:5.2f}% missing | B={miss_b:5.2f}% missing")

    print("\n" + "=" * 72)
    print("4. CORRUPTION FREQUENCIES ON TRUE POSITIVES")
    print("=" * 72)
    tp_pairs = [(aid, bid) for aid, bids in a_to_b.items() for bid in bids]
    n_tp = len(tp_pairs)

    swap_a = swap_b = 0
    jur_both_match = jur_both_mismatch = jur_one_missing = jur_both_missing = 0
    date_exact = date_swapped_slash = date_year_only = date_conflict_md = date_conflict_year = date_missing = 0
    lev_sims = []
    jw_sims = []
    pair_details = []

    for aid, bid in tp_pairs:
        ra, rb = map_a[aid], map_b[bid]
        # Swapped city/address
        if looks_like_address(ra["city"]) and ra["address_line"] and not looks_like_address(ra["address_line"]):
            swap_a += 1
        if looks_like_address(rb["city"]) and rb["address_line"] and not looks_like_address(rb["address_line"]):
            swap_b += 1

        # Jurisdiction
        ja, jb = ra["jurisdiction"].strip().upper(), rb["jurisdiction"].strip().upper()
        if not ja and not jb:
            jur_both_missing += 1
        elif not ja or not jb:
            jur_one_missing += 1
        elif ja == jb:
            jur_both_match += 1
        else:
            jur_both_mismatch += 1

        # Dates
        ya, mda = parse_date(ra["incorporated"])
        yb, mdb = parse_date(rb["incorporated"])
        if ya is None or yb is None:
            date_missing += 1
        elif ya != yb:
            date_conflict_year += 1
        else:
            if not mda or not mdb:
                date_year_only += 1
            elif mda & mdb:
                if len(mda) == 2 or len(mdb) == 2:
                    if mda == mdb and len(mda) == 1:
                        date_exact += 1
                    else:
                        date_swapped_slash += 1
                else:
                    date_exact += 1
            else:
                date_conflict_md += 1

        # Name similarity
        na = ra["name"].strip().lower()
        nb = rb["name"].strip().lower()
        ls = Levenshtein.normalized_similarity(na, nb)
        jw = JaroWinkler.normalized_similarity(na, nb)
        lev_sims.append(ls)
        jw_sims.append(jw)
        pair_details.append((ls, jw, aid, bid, ra, rb))

    print(f"Total TP pairs: {n_tp}")
    print(f"Swapped city/addr in A: {swap_a} ({swap_a/n_tp*100:.2f}%), in B: {swap_b} ({swap_b/n_tp*100:.2f}%)")
    print(f"Jurisdiction: match={jur_both_match} ({jur_both_match/n_tp*100:.2f}%), "
          f"mismatch={jur_both_mismatch} ({jur_both_mismatch/n_tp*100:.2f}%), "
          f"one_missing={jur_one_missing} ({jur_one_missing/n_tp*100:.2f}%), "
          f"both_missing={jur_both_missing} ({jur_both_missing/n_tp*100:.2f}%)")
    print(f"Date: exact={date_exact} ({date_exact/n_tp*100:.2f}%), "
          f"slash_ambig_match={date_swapped_slash} ({date_swapped_slash/n_tp*100:.2f}%), "
          f"year_only={date_year_only} ({date_year_only/n_tp*100:.2f}%), "
          f"md_conflict={date_conflict_md} ({date_conflict_md/n_tp*100:.2f}%), "
          f"year_conflict={date_conflict_year} ({date_conflict_year/n_tp*100:.2f}%), "
          f"missing={date_missing} ({date_missing/n_tp*100:.2f}%)")

    # Date format inventory across all rows
    dfmt_a = Counter(classify_date_format(r["incorporated"]) for r in rows_a)
    dfmt_b = Counter(classify_date_format(r["incorporated"]) for r in rows_b)
    print("\nDate format inventory (A):", dict(dfmt_a.most_common(15)))
    print("Date format inventory (B):", dict(dfmt_b.most_common(15)))

    lev_sorted = sorted(lev_sims)
    jw_sorted = sorted(jw_sims)
    print(f"\nName Levenshtein sim: min={lev_sorted[0]:.3f}, p01={lev_sorted[int(0.01*n_tp)]:.3f}, "
          f"p05={lev_sorted[int(0.05*n_tp)]:.3f}, p50={lev_sorted[int(0.5*n_tp)]:.3f}")
    print(f"Name JaroWinkler sim: min={jw_sorted[0]:.3f}, p01={jw_sorted[int(0.01*n_tp)]:.3f}, "
          f"p05={jw_sorted[int(0.05*n_tp)]:.3f}, p50={jw_sorted[int(0.5*n_tp)]:.3f}")

    print("\nBottom 20 lowest-similarity TP pairs (by Levenshtein on raw lowercased name):")
    pair_details.sort(key=lambda x: x[0])
    for ls, jw, aid, bid, ra, rb in pair_details[:20]:
        print(f"  lev={ls:.3f} jw={jw:.3f} | {aid}: {ra['name']!r} [{ra['jurisdiction']},{ra['city']},{ra['address_line']},{ra['incorporated']}]")
        print(f"                      | {bid}: {rb['name']!r} [{rb['jurisdiction']},{rb['city']},{rb['address_line']},{rb['incorporated']}]")

    print("\n" + "=" * 72)
    print("5. LEGAL SUFFIX & CITY ABBREVIATION INVENTORY (FULL A + B)")
    print("=" * 72)
    tail_tokens = Counter()
    two_tail_tokens = Counter()
    for r in rows_a + rows_b:
        toks = r["name"].strip().split()
        if toks:
            tail_tokens[toks[-1]] += 1
        if len(toks) >= 2:
            two_tail_tokens[" ".join(toks[-2:])] += 1
    print("Top 35 last tokens:", tail_tokens.most_common(35))
    print("Top 35 last-2 tokens:", two_tail_tokens.most_common(35))

    city_3 = Counter()
    city_full = Counter()
    for r in rows_a + rows_b:
        c = r["city"].strip()
        if not c:
            continue
        if len(c) == 3 and c.isupper() and c.isalpha():
            city_3[c] += 1
        elif len(c) <= 4 and c.isupper():
            city_3[c] += 1
        elif not looks_like_address(c):
            city_full[c] += 1
    print(f"\nUnique 3-4 letter uppercase city codes ({len(city_3)}):", city_3.most_common(30))
    print(f"Top 30 full city names ({len(city_full)}):", city_full.most_common(30))


if __name__ == "__main__":
    main()
