"""Date parsing with explicit locale handling (linear time, no regex).

Numeric dates like ``03/04/2024`` are genuinely ambiguous. The locale decides the order
(en_US = month first, others = day first) and the result is marked ``ambiguous`` whenever
the other order would also be a valid date, so downstream code can lower confidence.
"""

from __future__ import annotations

from datetime import date
from typing import NamedTuple

MONTHS: dict[str, int] = {}
for _i, _names in enumerate(
    [
        ("jan", "january", "januar", "janvier"),
        ("feb", "february", "februar", "fevrier", "février"),
        ("mar", "march", "märz", "marz", "mars"),
        ("apr", "april", "avril"),
        ("may", "mai"),
        ("jun", "june", "juni", "juin"),
        ("jul", "july", "juli", "juillet"),
        ("aug", "august", "août", "aout"),
        ("sep", "sept", "september", "septembre"),
        ("oct", "october", "oktober", "octobre"),
        ("nov", "november", "novembre"),
        ("dec", "december", "dezember", "decembre", "décembre"),
    ],
    start=1,
):
    for _n in _names:
        MONTHS[_n] = _i

DAY_FIRST_LOCALES = frozenset({"en_GB", "de_DE", "fr_FR"})
SEPARATORS = "/.-"
MAX_TOKEN_LEN = 24


class ParsedDate(NamedTuple):
    value: date
    ambiguous: bool


def _make(y: int, m: int, d: int) -> date | None:
    if not (1900 <= y <= 2100):
        return None
    try:
        return date(y, m, d)
    except ValueError:
        return None


def _split_numeric(token: str) -> list[str] | None:
    """Split ``a/b/c`` on a single consistent separator character."""
    for sep in SEPARATORS:
        if sep in token:
            parts = token.split(sep)
            if len(parts) == 3 and all(p.isascii() and p.isdigit() for p in parts):
                return parts
            return None
    return None


def _year(text: str) -> int | None:
    if len(text) == 4:
        return int(text)
    if len(text) == 2:
        return 2000 + int(text)  # two-digit years are assumed to be 20xx
    return None


def parse_numeric_date(token: str, locale: str) -> ParsedDate | None:
    if len(token) > MAX_TOKEN_LEN:
        return None
    parts = _split_numeric(token)
    if parts is None:
        return None
    a, b, c = parts
    if len(a) == 4:  # ISO-like yyyy-mm-dd is unambiguous
        parsed = _make(int(a), int(b), int(c)) if len(b) <= 2 and len(c) <= 2 else None
        return ParsedDate(parsed, False) if parsed else None
    if len(a) > 2 or len(b) > 2:
        return None
    year = _year(c)
    if year is None:
        return None
    first, second = int(a), int(b)
    day_first = locale in DAY_FIRST_LOCALES
    day, month = (first, second) if day_first else (second, first)
    parsed = _make(year, month, day)
    if parsed is None:  # maybe only the other order is valid, e.g. 25/12/2024 under en_US
        swapped = _make(year, day, month)
        return ParsedDate(swapped, False) if swapped else None
    ambiguous = first != second and first <= 12 and second <= 12
    return ParsedDate(parsed, ambiguous)


def _clean(word: str) -> str:
    return word.strip(".,;:").lower()


def parse_text_date(words: list[str]) -> ParsedDate | None:
    """Parse ``12 March 2024``, ``March 12, 2024`` or ``12-Mar-2024`` from 1-3 words."""
    if len(words) == 1 and "-" in words[0]:
        words = words[0].split("-")
    if len(words) != 3:
        return None
    w = [_clean(x) for x in words]
    for day_i, mon_i in ((0, 1), (1, 0)):
        month = MONTHS.get(w[mon_i])
        day_txt = w[day_i].removesuffix("st").removesuffix("nd").removesuffix("rd").removesuffix("th")
        if month and day_txt.isascii() and day_txt.isdigit() and w[2].isascii() and w[2].isdigit():
            year = _year(w[2])
            if year is not None and len(day_txt) <= 2:
                parsed = _make(year, month, int(day_txt))
                if parsed:
                    return ParsedDate(parsed, False)
    return None


def find_date(tokens: list[str], locale: str) -> tuple[ParsedDate, str] | None:
    """Scan ``tokens`` left to right for the first parseable date; returns it and its raw text."""
    for i, tok in enumerate(tokens):
        numeric = parse_numeric_date(tok.strip(".,;:"), locale)
        if numeric:
            return numeric, tok
        if i + 3 <= len(tokens):
            text = parse_text_date(tokens[i : i + 3])
            if text:
                return text, " ".join(tokens[i : i + 3])
        textual = parse_text_date([tok]) if "-" in tok else None
        if textual:
            return textual, tok
    return None
