"""Deterministic field repair, canonicalization, and dynamic city/jurisdiction inference."""
from __future__ import annotations

import csv
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Tuple


SENTINELS = frozenset({"-", "--", "n/a", "na", "null", "none", "unknown", "?"})

ADDR_KEYWORDS = frozenset({
    "compound", "tower", "estate", "park", "centre", "center", "house",
    "works", "phase", "chambers", "zone", "road", "street", "avenue", "plaza",
    "industrial", "business", "trade", "commerce", "complex", "annex", "block",
    "floor", "suite", "building", "bldg", "rd", "st", "ave", "blvd", "lane",
    "drive", "way", "court", "square", "sector", "plot", "unit", "export",
    "promotion", "ii", "iii", "iv",
})

MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}

SUFFIX_TO_JUR = {
    "GMBH": "DE",
    "AG": "DE",
    "KK": "JP",
    "PTE_LTD": "SG",
    "FZE": "AE",
    "SARL": "FR",
    "LTDA": "BR",
    "BV": "NL",
    "NV": "NL",
    "PVT_LTD": "IN",
}

LEGAL_SUFFIX_PATTERNS: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?:\s+|^)(?:pte\s+ltd|pte\s+limited|pteltd)$"), "PTE_LTD"),
    (re.compile(r"(?:\s+|^)(?:private\s+limited|private\s+ltd|pvt\s+ltd|pvt\s+limited|p\s+ltd|p\s+limited|pvtltd)$"), "PVT_LTD"),
    (re.compile(r"(?:\s+|^)(?:co\s+ltd|co\s+limited|company\s+limited|coltd)$"), "CO_LTD"),
    (re.compile(r"(?:\s+|^)(?:kabushiki\s+kaisha|kk)$"), "KK"),
    (re.compile(r"(?:\s+|^)(?:aktiengesellschaft|ag)$"), "AG"),
    (re.compile(r"(?:\s+|^)gmbh$"), "GMBH"),
    (re.compile(r"(?:\s+|^)sarl$"), "SARL"),
    (re.compile(r"(?:\s+|^)ltda$"), "LTDA"),
    (re.compile(r"(?:\s+|^)bv$"), "BV"),
    (re.compile(r"(?:\s+|^)nv$"), "NV"),
    (re.compile(r"(?:\s+|^)fze$"), "FZE"),
    (re.compile(r"(?:\s+|^)plc$"), "PLC"),
    (re.compile(r"(?:\s+|^)llc$"), "LLC"),
    (re.compile(r"(?:\s+|^)(?:inc|incorporated|incorrporated)$"), "INC"),
    (re.compile(r"(?:\s+|^)(?:corp|corporation)$"), "CORP"),
    (re.compile(r"(?:\s+|^)sa$"), "SA"),
    (re.compile(r"(?:\s+|^)(?:ltd|limited|limietd|lmited)$"), "LTD"),
]

_RE_YEAR = re.compile(r"^\d{4}$")
_RE_ISO = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_RE_SLASH = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})$")
_RE_DMY = re.compile(r"^(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})$")
_RE_MDY = re.compile(r"^([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})$")
_RE_LEAD_NUM = re.compile(r"^\s*(\d+)\b")
_RE_ALPHA_WORDS = re.compile(r"[a-z]+")
_RE_NON_ALNUM_SPACE = re.compile(r"[^a-z0-9\s]")
_RE_MULTI_SPACE = re.compile(r"\s+")

_WORD_EXPANSIONS = [
    (re.compile(r"\bbros\b"), "brothers"),
    (re.compile(r"\bintl\b"), "international"),
    (re.compile(r"\binds\b"), "industries"),
    (re.compile(r"\bind\b"), "industries"),
    (re.compile(r"\bmfg\b"), "manufacturing"),
    (re.compile(r"\bent\b"), "enterprises"),
    (re.compile(r"\b(?:engg|eng)\b"), "engineering"),
    (re.compile(r"\belec\b"), "electronics"),
    (re.compile(r"\bchem\b"), "chemicals"),
    (re.compile(r"\b(?:pharma|pharm)\b"), "pharmaceuticals"),
    (re.compile(r"\btech\b"), "technologies"),
    (re.compile(r"\binfra\b"), "infrastructure"),
    (re.compile(r"\bsys\b"), "systems"),
    (re.compile(r"\blog\b"), "logistics"),
    (re.compile(r"\bo\s*/\s*s\b"), "overseas"),
    (re.compile(r"\bo\s+s\b"), "overseas"),
]


def _clean_sentinel(s: str) -> str:
    s = s.strip()
    return "" if s.lower() in SENTINELS else s


def _strip_accents(s: str) -> str:
    nfkd = unicodedata.normalize("NFKD", s)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def _norm_text(s: str) -> str:
    if not s:
        return ""
    s = _strip_accents(s).lower()
    s = s.replace("&", " and ")
    s = _RE_NON_ALNUM_SPACE.sub(" ", s)
    return _RE_MULTI_SPACE.sub(" ", s).strip()


def _looks_like_address(val: str) -> bool:
    if not val:
        return False
    if any(c.isdigit() for c in val) or "," in val:
        return True
    tokens = set(_RE_ALPHA_WORDS.findall(_strip_accents(val).lower()))
    return bool(tokens & ADDR_KEYWORDS)


def parse_date(s: str) -> Tuple[Optional[int], FrozenSet[Tuple[int, int]]]:
    s = _clean_sentinel(s)
    if not s:
        return None, frozenset()
    if _RE_YEAR.match(s):
        return int(s), frozenset()
    m = _RE_ISO.match(s)
    if m:
        return int(m.group(1)), frozenset({(int(m.group(2)), int(m.group(3)))})
    m = _RE_SLASH.match(s)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        cands = set()
        if 1 <= a <= 12 and 1 <= b <= 31:
            cands.add((a, b))
        if 1 <= b <= 12 and 1 <= a <= 31:
            cands.add((b, a))
        return y, frozenset(cands)
    m = _RE_DMY.match(s)
    if m:
        d, mon_s, y = int(m.group(1)), m.group(2).lower(), int(m.group(3))
        mon = MONTH_MAP.get(mon_s)
        if mon is not None:
            return y, frozenset({(mon, d)})
    m = _RE_MDY.match(s)
    if m:
        mon_s, d, y = m.group(1).lower(), int(m.group(2)), int(m.group(3))
        mon = MONTH_MAP.get(mon_s)
        if mon is not None:
            return y, frozenset({(mon, d)})
    return None, frozenset()


def parse_name(raw_name: str) -> Tuple[str, str, str, str, List[str], str]:
    """Return (raw_clean, core_name, core_nospace, legal_form, tokens, first_token)."""
    if not raw_name:
        return "", "", "", "NONE", [], ""
    s = _strip_accents(raw_name).lower()
    s = s.replace("&", " and ")
    # Keep slash for o/s expansion before stripping punctuation
    s = re.sub(r"\bo\s*/\s*s\b", " overseas ", s)
    s_nodot = s.replace(".", "")
    s_clean = _RE_NON_ALNUM_SPACE.sub(" ", s_nodot)
    s_clean = _RE_MULTI_SPACE.sub(" ", s_clean).strip()

    legal_form = "NONE"
    core = s_clean
    for pat, form in LEGAL_SUFFIX_PATTERNS:
        m = pat.search(core)
        if m:
            legal_form = form
            core = core[: m.start()].strip()
            break

    for pat, repl in _WORD_EXPANSIONS:
        core = pat.sub(repl, core)
    core = _RE_MULTI_SPACE.sub(" ", core).strip()

    core_nospace = core.replace(" ", "")
    tokens = core.split() if core else []
    first_token = tokens[0] if tokens else ""
    return s_clean, core, core_nospace, legal_form, tokens, first_token


@dataclass
class RegisterData:
    n: int
    record_ids: List[str]
    raw_names: List[str]
    raw_clean: List[str]
    core_name: List[str]
    core_nospace: List[str]
    legal_form: List[str]
    tokens: List[List[str]]
    first_token: List[str]
    jur_raw: List[str]
    jur_inf: List[str]
    city_norm: List[str]
    city_canon: List[str]
    city_is_abbrev: List[bool]
    addr_clean: List[str]
    street_num: List[Optional[int]]
    street_type: List[str]
    inc_year: List[Optional[int]]
    inc_md: List[FrozenSet[Tuple[int, int]]]
    full_date_keys: List[List[Tuple[int, int, int]]]
    raw_rows: Optional[List[Dict[str, str]]] = None


def _load_raw_csv(path: str) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _repair_row_fields(row: Dict[str, str]) -> Tuple[str, str, str, str, str, str]:
    rid = _clean_sentinel(row["record_id"])
    name = _clean_sentinel(row["name"])
    jur = _clean_sentinel(row["jurisdiction"]).upper()
    city = _clean_sentinel(row["city"])
    addr = _clean_sentinel(row["address_line"])
    inc = _clean_sentinel(row["incorporated"])

    # Repair swapped city / address_line (including one-sided swaps where address_line is empty)
    city_is_addr = _looks_like_address(city)
    addr_is_addr = _looks_like_address(addr)
    if city_is_addr and (not addr or not addr_is_addr):
        city, addr = addr, city

    # Extract trailing comma-delimited token from address_line if city is empty
    if not city and "," in addr:
        tail = addr.rsplit(",", 1)[1].strip()
        if tail and not _looks_like_address(tail):
            city = tail

    return rid, name, jur, city, addr, inc


def load_and_normalize_pair(
    path_a: str, path_b: str, keep_raw: bool = False
) -> Tuple[RegisterData, RegisterData]:
    """Load both CSVs, repair fields, and infer dynamic city & jurisdiction maps."""
    raw_a = _load_raw_csv(path_a)
    raw_b = _load_raw_csv(path_b)

    rep_a = [_repair_row_fields(r) for r in raw_a]
    rep_b = [_repair_row_fields(r) for r in raw_b]

    full_cities_by_jur: Dict[str, Counter[str]] = defaultdict(Counter)
    full_cities_global: Counter[str] = Counter()
    city_to_jur_counts: Dict[str, Counter[str]] = defaultdict(Counter)

    for rid, name, jur, city, addr, inc in rep_a + rep_b:
        if not city:
            continue
        is_code = (2 <= len(city) <= 4 and city.isupper() and city.isalpha())
        cn = _norm_text(city)
        if not cn:
            continue
        if not is_code and len(cn) > 4:
            full_cities_global[cn] += 1
            if jur:
                full_cities_by_jur[jur][cn] += 1
                city_to_jur_counts[cn][jur] += 1

    abbrev_jur_map: Dict[Tuple[str, str], str] = {}
    for jur, city_cnts in full_cities_by_jur.items():
        prefix_cands: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
        for full_c, cnt in city_cnts.items():
            if len(full_c) >= 3:
                prefix_cands[full_c[:3]].append((full_c, cnt))
            if len(full_c) >= 4:
                prefix_cands[full_c[:4]].append((full_c, cnt))
        for code, cands in prefix_cands.items():
            cands.sort(key=lambda x: -x[1])
            if len(cands) == 1 or cands[0][1] > 3 * cands[1][1]:
                abbrev_jur_map[(jur, code)] = cands[0][0]

    abbrev_global_map: Dict[str, str] = {}
    prefix_global: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    for full_c, cnt in full_cities_global.items():
        if len(full_c) >= 3:
            prefix_global[full_c[:3]].append((full_c, cnt))
    for code, cands in prefix_global.items():
        cands.sort(key=lambda x: -x[1])
        if len(cands) == 1 or cands[0][1] > 5 * cands[1][1]:
            abbrev_global_map[code] = cands[0][0]

    city_to_jur: Dict[str, str] = {}
    for cn, j_cnts in city_to_jur_counts.items():
        total = sum(j_cnts.values())
        top_jur, top_cnt = j_cnts.most_common(1)[0]
        if total >= 2 and top_cnt / total >= 0.90:
            city_to_jur[cn] = top_jur

    def build_register(rep_rows, raw_rows) -> RegisterData:
        n = len(rep_rows)
        record_ids: List[str] = []
        raw_names: List[str] = []
        raw_clean: List[str] = []
        core_name: List[str] = []
        core_nospace: List[str] = []
        legal_form: List[str] = []
        tokens: List[List[str]] = []
        first_token: List[str] = []
        jur_raw: List[str] = []
        jur_inf: List[str] = []
        city_norm: List[str] = []
        city_canon: List[str] = []
        city_is_abbrev: List[bool] = []
        addr_clean: List[str] = []
        street_num: List[Optional[int]] = []
        street_type: List[str] = []
        inc_year: List[Optional[int]] = []
        inc_md: List[FrozenSet[Tuple[int, int]]] = []
        full_date_keys: List[List[Tuple[int, int, int]]] = []

        for rid, name, jur, city, addr, inc in rep_rows:
            record_ids.append(rid)
            raw_names.append(name)
            rc, cn, cns, lf, toks, ft = parse_name(name)
            raw_clean.append(rc)
            core_name.append(cn)
            core_nospace.append(cns)
            legal_form.append(lf)
            tokens.append(toks)
            first_token.append(ft)

            is_code = (2 <= len(city) <= 4 and city.isupper() and city.isalpha())
            cn_city = _norm_text(city)
            city_norm.append(cn_city)

            resolved = cn_city
            was_abbrev = False
            if is_code and cn_city:
                if jur and (jur, cn_city) in abbrev_jur_map:
                    resolved = abbrev_jur_map[(jur, cn_city)]
                    was_abbrev = True
                elif cn_city in abbrev_global_map:
                    resolved = abbrev_global_map[cn_city]
                    was_abbrev = True
            city_canon.append(resolved)
            city_is_abbrev.append(was_abbrev)

            jur_raw.append(jur)
            if jur:
                j_inf = jur
            elif resolved and resolved in city_to_jur:
                j_inf = city_to_jur[resolved]
            elif lf in SUFFIX_TO_JUR:
                j_inf = SUFFIX_TO_JUR[lf]
            else:
                j_inf = ""
            jur_inf.append(j_inf)

            # Address & street_type
            if addr:
                head_part = addr.split(",", 1)[0]
                m_num = _RE_LEAD_NUM.match(head_part)
                if m_num:
                    snum = int(m_num.group(1))
                    stype = _norm_text(head_part[m_num.end():])
                else:
                    snum = None
                    stype = _norm_text(head_part)
                ac = _norm_text(addr)
            else:
                snum = None
                stype = ""
                ac = ""
            street_num.append(snum)
            street_type.append(stype)
            addr_clean.append(ac)

            y, md = parse_date(inc)
            inc_year.append(y)
            inc_md.append(md)
            if y is not None and md:
                full_date_keys.append([(y, m, d) for m, d in md])
            else:
                full_date_keys.append([])

        return RegisterData(
            n=n,
            record_ids=record_ids,
            raw_names=raw_names,
            raw_clean=raw_clean,
            core_name=core_name,
            core_nospace=core_nospace,
            legal_form=legal_form,
            tokens=tokens,
            first_token=first_token,
            jur_raw=jur_raw,
            jur_inf=jur_inf,
            city_norm=city_norm,
            city_canon=city_canon,
            city_is_abbrev=city_is_abbrev,
            addr_clean=addr_clean,
            street_num=street_num,
            street_type=street_type,
            inc_year=inc_year,
            inc_md=inc_md,
            full_date_keys=full_date_keys,
            raw_rows=raw_rows if keep_raw else None,
        )

    return build_register(rep_a, raw_a), build_register(rep_b, raw_b)
