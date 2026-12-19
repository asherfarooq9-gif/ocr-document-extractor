"""Money parsing with explicit locale handling and linear-time scanning.

No regular expressions: every function is a single pass over the token, so adversarial
OCR output cannot trigger catastrophic backtracking. Tokens longer than ``MAX_TOKEN_LEN``
are rejected outright.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import NamedTuple

MAX_TOKEN_LEN = 32

# (decimal separator, thousands separators accepted)
LOCALE_SEPARATORS: dict[str, tuple[str, str]] = {
    "en_US": (".", ","),
    "en_GB": (".", ","),
    "de_DE": (",", ".'"),
    "fr_FR": (",", ".\u00a0\u202f"),
}

CURRENCY_SYMBOLS: dict[str, str] = {"$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY", "₹": "INR"}
CURRENCY_CODES = frozenset({"USD", "EUR", "GBP", "JPY", "CHF", "CAD", "AUD", "INR"})


class Money(NamedTuple):
    amount: Decimal
    currency: str | None


def detect_currency(token: str) -> str | None:
    """Currency from a symbol or ISO code embedded in ``token`` (e.g. ``$12.00``, ``EUR``)."""
    if len(token) > MAX_TOKEN_LEN:
        return None
    for symbol, code in CURRENCY_SYMBOLS.items():
        if symbol in token:
            return code
    upper = token.strip(".,:;()").upper()
    return upper if upper in CURRENCY_CODES else None


def _strip_currency(token: str) -> tuple[str, str | None]:
    """Remove a leading/trailing currency symbol or 3-letter code; return (rest, currency)."""
    currency: str | None = None
    out = token
    for symbol, code in CURRENCY_SYMBOLS.items():
        if symbol in out:
            currency = code
            out = out.replace(symbol, "")
    # glued ISO codes such as "EUR12.00" or "12.00USD"
    for code in CURRENCY_CODES:
        if out.upper().startswith(code):
            currency, out = code, out[3:]
        elif out.upper().endswith(code):
            currency, out = code, out[:-3]
    return out, currency


def parse_money(token: str, locale: str = "en_US") -> Money | None:
    """Parse one token like ``$1,234.50``, ``(25.00)``, ``-3,50`` or ``12.00-``.

    Returns ``None`` for anything that is not unambiguously a number under ``locale``.
    Negative forms: leading ``-``, trailing ``-``, or accounting parentheses.
    """
    if not token or len(token) > MAX_TOKEN_LEN or locale not in LOCALE_SEPARATORS:
        return None
    decimal_sep, thousands = LOCALE_SEPARATORS[locale]
    text, currency = _strip_currency(token.strip())
    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative, text = True, text[1:-1]
    if text.startswith(("-", "\u2212")):
        negative, text = True, text[1:]
    if text.endswith(("-", "\u2212")):
        negative, text = True, text[:-1]
    if text.startswith("+"):
        text = text[1:]
    if not text:
        return None
    digits: list[str] = []
    seen_decimal = False
    group_len = -1  # digits since the last thousands separator; -1 = none seen yet
    frac_len = 0
    for ch in text:
        if ch.isascii() and ch.isdigit():
            digits.append(ch)
            if seen_decimal:
                frac_len += 1
            elif group_len >= 0:
                group_len += 1
        elif ch == decimal_sep and not seen_decimal:
            if group_len not in (-1, 3):  # "1,23.45" is malformed
                return None
            seen_decimal = True
            digits.append(".")
        elif ch in thousands and not seen_decimal:
            first_group = group_len == -1
            if not digits or (first_group and len(digits) > 3) or (not first_group and group_len != 3):
                return None  # groups must be 1-3 digits, then exactly 3
            group_len = 0
        else:
            return None
    if group_len not in (-1, 3) and not seen_decimal:
        return None  # trailing partial group, e.g. "1,23" in en_US is NOT 123
    if seen_decimal and frac_len == 0:
        return None  # "12." is a sentence end, not an amount
    if not any(c.isdigit() for c in digits):
        return None
    try:
        value = Decimal("".join(digits))
    except InvalidOperation:
        return None
    return Money(-value if negative else value, currency)
