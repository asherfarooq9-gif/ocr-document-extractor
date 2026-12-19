"""Rule-based field extraction over OCR words.

Design constraints:
* LINEAR TIME. OCR text is attacker-influenced, so there are no regexes with nested
  quantifiers (or regexes at all): everything is single passes over whitespace tokens,
  with hard caps on lines/words/token length.
* Each field reports a confidence = OCR confidence of the words used x a rule strength
  (a labelled match is stronger than a positional guess). These are heuristic scores,
  not calibrated probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

from ocr_extractor.parsing.dates import find_date
from ocr_extractor.parsing.money import detect_currency, parse_money
from ocr_extractor.schema import Extracted, LineItem, OcrLine, OcrPage, OcrWord

MAX_LINES = 400
MAX_WORDS_PER_LINE = 60
MAX_ID_LEN = 32

INVOICE_WORDS = frozenset({"invoice", "inv", "receipt", "rechnung", "facture", "bill"})
ID_FILLERS = frozenset({"no", "number", "nr", "num", "id", "n°", "nº", "#", "", "n"})
SUBTOTAL_WORDS = frozenset({"subtotal", "zwischensumme", "sous-total", "sub-total"})
TAX_WORDS = frozenset({"tax", "vat", "gst", "mwst", "ust", "tva", "hst"})
TAX_ID_WORDS = frozenset({"id", "no", "number", "nr", "reg", "registration"})
TOTAL_WORDS = frozenset({"total", "gesamt", "summe", "gesamtbetrag", "montant"})
INCLUSIVE_WORDS = frozenset({"incl", "inkl", "ttc", "including", "inclusive", "gross", "brutto"})
DUE_WORDS = frozenset({"due", "fällig", "échéance", "echeance", "zahlbar"})
DATE_LABELS = frozenset({"date", "datum", "dated", "issued", "issue"})
NON_VENDOR_WORDS = frozenset(
    {
        "invoice",
        "receipt",
        "tax",
        "date",
        "bill",
        "number",
        "no",
        "page",
        "description",
        "qty",
        "credit",
        "note",
        "rechnung",
        "facture",
        "to",
        "ship",
        "thank",
        "total",
    }
)
VENDOR_PREFIXES = frozenset({"from", "seller", "vendor", "issued", "by"})
DESC_HEADERS = frozenset({"description", "item", "items", "beschreibung", "désignation", "particulars"})
QTY_HEADERS = frozenset({"qty", "quantity", "menge", "qté"})
AMOUNT_HEADERS = frozenset({"price", "amount", "total", "betrag", "preis"})
UNIT_HEADERS = frozenset({"unit", "rate", "einzelpreis"})
PUNCT = ":.,;#()"


def norm(text: str) -> str:
    return text.strip(PUNCT + " ").lower()


@dataclass
class RuleResult:
    invoice_number: Extracted[str] = field(default_factory=Extracted[str])
    invoice_date: Extracted[date] = field(default_factory=Extracted[date])
    date_ambiguous: bool = False
    vendor: Extracted[str] = field(default_factory=Extracted[str])
    currency: Extracted[str] = field(default_factory=Extracted[str])
    subtotal: Extracted[Decimal] = field(default_factory=Extracted[Decimal])
    tax: Extracted[Decimal] = field(default_factory=Extracted[Decimal])
    total: Extracted[Decimal] = field(default_factory=Extracted[Decimal])
    line_items: list[LineItem] = field(default_factory=list)


def _words(line: OcrLine) -> list[OcrWord]:
    return line.words[:MAX_WORDS_PER_LINE]


def _tokens(line: OcrLine) -> list[str]:
    return [norm(w.text) for w in _words(line)]


def _is_id_like(text: str) -> bool:
    core = text.strip(":#.,;")
    if not core or len(core) > MAX_ID_LEN or not any(c.isdigit() for c in core):
        return False
    return all(c.isalnum() or c in "-_/" for c in core)


def find_invoice_number(lines: list[OcrLine]) -> Extracted[str]:
    for line in lines:
        words = _words(line)
        for i, w in enumerate(words):
            key = norm(w.text)
            glued = key.startswith("inv") and "-" in key and _is_id_like(w.text)
            if glued:
                return Extracted[str](value=w.text.strip(":#.,;"), confidence=w.confidence * 0.85, raw=w.text)
            if key.split("#")[0] not in INVOICE_WORDS and key not in INVOICE_WORDS:
                continue
            for cand in words[i + 1 : i + 5]:
                text = cand.text.lstrip("#")
                if norm(cand.text) in ID_FILLERS:
                    continue
                if _is_id_like(text):
                    return Extracted[str](
                        value=text.strip(":#.,;"), confidence=cand.confidence, raw=cand.text
                    )
                break  # a non-filler, non-id word ("date", "to"...) ends the lookahead
    return Extracted[str]()


def find_invoice_date(lines: list[OcrLine], locale: str) -> tuple[Extracted[date], bool]:
    fallback: tuple[Extracted[date], bool] | None = None
    for line in lines:
        words = _words(line)
        toks = [norm(w.text) for w in words]
        if any(t in DUE_WORDS for t in toks):
            continue
        labelled = any(t in DATE_LABELS for t in toks)
        found = find_date([w.text for w in words], locale)
        if not found:
            continue
        parsed, raw = found
        used = [w.confidence for w in words if w.text in raw.split() or raw.startswith(w.text)]
        conf = (sum(used) / len(used) if used else line.confidence) * (1.0 if labelled else 0.75)
        if parsed.ambiguous:
            conf *= 0.7
        result = (
            Extracted[date](value=parsed.value, confidence=min(conf, 1.0), raw=raw),
            parsed.ambiguous,
        )
        if labelled:
            return result
        fallback = fallback or result
    return fallback or (Extracted[date](), False)


def find_vendor(lines: list[OcrLine]) -> Extracted[str]:
    """First top-of-page line with name-like text, cut at the first label word, so
    ``Maple Finch Studio INVOICE`` (name and title on one OCR line) yields the name."""
    for line in lines[:8]:
        words = _words(line)
        start = 1 if words and norm(words[0].text) in VENDOR_PREFIXES else 0
        kept: list[OcrWord] = []
        for w in words[start:]:
            if norm(w.text) in NON_VENDOR_WORDS:
                break
            kept.append(w)
        text = " ".join(w.text for w in kept).strip(" :")
        alpha = sum(c.isalpha() for c in text)
        digits = sum(c.isdigit() for c in text)
        if alpha >= 3 and alpha > 2 * digits:
            conf = sum(w.confidence for w in kept) / len(kept) * 0.8
            return Extracted[str](value=text, confidence=conf, raw=line.text)
    return Extracted[str]()


@dataclass
class _Amount:
    value: Decimal
    word: OcrWord
    currency: str | None


def _money_tokens(line: OcrLine, locale: str) -> list[_Amount]:
    out: list[_Amount] = []
    for w in _words(line):
        m = parse_money(w.text.strip(":;"), locale)
        if m is not None:
            out.append(_Amount(m.amount, w, m.currency))
    return out


def _line_amount(line: OcrLine, locale: str) -> _Amount | None:
    """Right-most amount on a label line; prefer tokens with a decimal part (not ``10`` of ``10 %``)."""
    amounts = _money_tokens(line, locale)
    decimals = [a for a in amounts if any(c in a.word.text for c in ".,") and "%" not in a.word.text]
    if decimals:
        return decimals[-1]
    words = _words(line)
    if amounts and not any("%" in w.text for w in words):
        # An integer only counts if nothing but a currency marker follows it: this rejects
        # prose such as "Total due within 30 days".
        tail = words[words.index(amounts[-1].word) + 1 :]
        if all(detect_currency(w.text) for w in tail):
            return amounts[-1]
    return None


def classify_line(line: OcrLine) -> str | None:
    """'subtotal' | 'tax' | 'total' | None, from label words only."""
    toks = _tokens(line)
    tokset = set(toks)
    if tokset & SUBTOTAL_WORDS or any(
        a == "sub" and b == "total" for a, b in zip(toks, toks[1:], strict=False)
    ):
        return "subtotal"
    if tokset & TAX_WORDS:
        if tokset & TAX_ID_WORDS:
            return None
        # "Total incl. VAT 119.00" is the grand total; "VAT 19.00" / "Total VAT 19.00" is the tax
        return "total" if (tokset & TOTAL_WORDS and tokset & INCLUSIVE_WORDS) else "tax"
    if (
        tokset & TOTAL_WORDS
        or ("amount" in tokset and "due" in tokset)
        or ("balance" in tokset and "due" in tokset)
    ):
        return "total"
    return None


def find_totals(
    lines: list[OcrLine], locale: str
) -> tuple[Extracted[Decimal], Extracted[Decimal], Extracted[Decimal], Extracted[str]]:
    found: dict[str, _Amount] = {}
    for line in lines:
        kind = classify_line(line)
        if kind is None:
            continue
        amount = _line_amount(line, locale)
        if amount is not None:
            found[kind] = amount  # later lines win: grand totals sit below partial ones

    def wrap(kind: str) -> Extracted[Decimal]:
        a = found.get(kind)
        if a is None:
            return Extracted[Decimal]()
        return Extracted[Decimal](value=a.value, confidence=a.word.confidence, raw=a.word.text)

    currency = _find_currency(lines, found, locale)
    return wrap("subtotal"), wrap("tax"), wrap("total"), currency


def _find_currency(lines: list[OcrLine], found: dict[str, _Amount], locale: str) -> Extracted[str]:
    for a in found.values():
        if a.currency:
            return Extracted[str](value=a.currency, confidence=a.word.confidence, raw=a.word.text)
    counts: dict[str, int] = {}
    for line in lines:
        for w in _words(line):
            code = detect_currency(w.text)
            if code:
                counts[code] = counts.get(code, 0) + 1
    if not counts:
        return Extracted[str]()
    best = max(counts, key=lambda k: counts[k])
    return Extracted[str](value=best, confidence=0.6, raw=best)


def _header_columns(tokens: list[str]) -> list[str] | None:
    """Numeric column layout from a table header, e.g. ``['qty', 'unit', 'amount']``."""
    if not any(t in DESC_HEADERS for t in tokens):
        return None
    cols: list[str] = []
    prev = ""
    for t in tokens:
        col = None
        if t in QTY_HEADERS:
            col = "qty"
        elif t in UNIT_HEADERS:
            col = "unit"
        elif t in AMOUNT_HEADERS:
            col = "unit" if prev == "unit" else "amount"  # "Unit Price" is one column
        if col and (not cols or cols[-1] != col):
            cols.append(col)
        prev = t
    return cols if "amount" in cols else None


def _number(text: str, locale: str) -> Decimal | None:
    m = parse_money(text.strip(":;").rstrip("xX"), locale)
    return m.amount if m else None


def parse_item_line(line: OcrLine, columns: list[str], locale: str) -> LineItem | None:
    words = [w for w in _words(line) if w.text.lower() != "x"]
    numeric: list[tuple[OcrWord, Decimal]] = []
    for w in reversed(words):
        if len(numeric) == len(columns):
            break
        value = _number(w.text, locale)
        if value is None:
            break
        numeric.append((w, value))
    numeric.reverse()
    if not numeric:
        return None
    desc_words = words[: len(words) - len(numeric)]
    description = " ".join(w.text for w in desc_words).strip()
    if not any(c.isalpha() for c in description):
        return None
    assigned = dict(zip(columns[len(columns) - len(numeric) :], numeric, strict=True))
    if "amount" not in assigned:
        return None
    used = [w.confidence for w in desc_words] + [w.confidence for w, _ in numeric]
    # Fewer numbers than header columns, or a number glued to the description, usually means
    # a misread column (e.g. quantity OCR'd as "Bh"): keep the item but force low confidence.
    ambiguous_columns = len(numeric) < len(columns) or _number(desc_words[-1].text, locale) is not None
    penalty = 0.5 if ambiguous_columns else 1.0
    return LineItem(
        description=description,
        quantity=assigned["qty"][1] if "qty" in assigned else None,
        unit_price=assigned["unit"][1] if "unit" in assigned else None,
        amount=assigned["amount"][1],
        confidence=sum(used) / len(used) * penalty,
    )


def find_line_items(lines: list[OcrLine], locale: str) -> list[LineItem]:
    columns: list[str] | None = None
    items: list[LineItem] = []
    for line in lines:
        if columns is None:
            columns = _header_columns(_tokens(line))
            continue
        if classify_line(line) is not None:
            break
        item = parse_item_line(line, columns, locale)
        if item:
            items.append(item)
    return items


def extract_with_rules(page: OcrPage, locale: str) -> RuleResult:
    lines = page.lines[:MAX_LINES]
    date_field, ambiguous = find_invoice_date(lines, locale)
    subtotal, tax, total, currency = find_totals(lines, locale)
    return RuleResult(
        invoice_number=find_invoice_number(lines),
        invoice_date=date_field,
        date_ambiguous=ambiguous,
        vendor=find_vendor(lines),
        currency=currency,
        subtotal=subtotal,
        tax=tax,
        total=total,
        line_items=find_line_items(lines, locale),
    )
