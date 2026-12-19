from __future__ import annotations

import time
from datetime import date
from decimal import Decimal as D

from helpers import page_from_lines
from ocr_extractor.extract.rules import extract_with_rules, parse_item_line

US = [
    "Maple Finch Studio INVOICE",
    "Invoice No: INV-2024-5446",
    "Date: 08/25/2025",
    "Due Date: 09/30/2025",
    "Description Qty Unit Price Amount",
    "Website hosting 3 48.96 146.88",
    "Loyalty credit 1 -5.00 -5.00",
    "Subtotal $141.88",
    "Tax (10%) $14.19",
    "Total $156.07",
]


def test_us_invoice_all_fields() -> None:
    r = extract_with_rules(page_from_lines(US), "en_US")
    assert r.invoice_number.value == "INV-2024-5446"
    assert r.invoice_date.value == date(2025, 8, 25)  # not the due date
    assert r.vendor.value == "Maple Finch Studio"
    assert (r.subtotal.value, r.tax.value, r.total.value) == (D("141.88"), D("14.19"), D("156.07"))
    assert r.currency.value == "USD"
    assert [i.amount for i in r.line_items] == [D("146.88"), D("-5.00")]
    assert r.line_items[0].quantity == 3 and r.line_items[0].unit_price == D("48.96")


def test_german_locale() -> None:
    lines = [
        "Orbit Cycle Repair",
        "Rechnung Nr: 2025-8329",
        "Datum: 05.08.2025",
        "Beschreibung Menge Einzelpreis Betrag",
        "Design review 5 90,21 451,05",
        "Zwischensumme 451,05 €",
        "MwSt (20%) 90,21 €",
        "Gesamtbetrag 541,26 €",
    ]
    r = extract_with_rules(page_from_lines(lines), "de_DE")
    assert r.invoice_number.value == "2025-8329"
    assert r.invoice_date.value == date(2025, 8, 5)
    assert r.total.value == D("541.26") and r.currency.value == "EUR"
    assert r.line_items[0].unit_price == D("90.21")


def test_receipt_columns_without_unit_price() -> None:
    lines = ["Cafe", "Receipt #: 00042", "Item Qty Price", "Coffee beans 2 7.00", "Total 7.00"]
    r = extract_with_rules(page_from_lines(lines), "en_US")
    assert r.invoice_number.value == "00042"
    assert r.line_items[0].quantity == 2 and r.line_items[0].amount == D("7.00")
    assert r.line_items[0].unit_price is None


def test_tax_percentage_not_mistaken_for_amount() -> None:
    r = extract_with_rules(page_from_lines(["VAT 20 % 12.00", "Total 72.00"]), "en_GB")
    assert r.tax.value == D("12.00")
    r2 = extract_with_rules(page_from_lines(["Tax rate 10%"]), "en_US")
    assert r2.tax.value is None


def test_tax_id_line_ignored() -> None:
    r = extract_with_rules(page_from_lines(["VAT No: 123456789", "Total 10.00"]), "en_GB")
    assert r.tax.value is None and r.total.value == D("10.00")


def test_ambiguous_date_flagged_and_lower_confidence() -> None:
    r = extract_with_rules(page_from_lines(["Date: 03/04/2024"]), "en_US")
    assert r.date_ambiguous and r.invoice_date.value == date(2024, 3, 4)
    clear = extract_with_rules(page_from_lines(["Date: 25/03/2024"]), "en_US")
    assert clear.invoice_date.confidence > r.invoice_date.confidence


def test_confidence_follows_ocr_confidence() -> None:
    hi = extract_with_rules(page_from_lines(["Total 10.00"], conf=0.95), "en_US")
    lo = extract_with_rules(page_from_lines(["Total 10.00"], conf=0.30), "en_US")
    assert lo.total.confidence < hi.total.confidence


def test_missing_everything_gives_none_not_exceptions() -> None:
    r = extract_with_rules(page_from_lines([]), "en_US")
    assert r.total.value is None and r.line_items == [] and r.vendor.value is None
    r = extract_with_rules(page_from_lines(["!!! ???", "...."]), "en_US")
    assert r.invoice_number.value is None


def test_item_line_without_amount_rejected() -> None:
    line = page_from_lines(["Just some words here"]).lines[0]
    assert parse_item_line(line, ["qty", "unit", "amount"], "en_US") is None


def test_linear_time_on_adversarial_text() -> None:
    """Pathological tokens must not blow up (ReDoS guard): time is bounded and tiny."""
    evil = ["1" * 5000 + "!", "," * 5000, "(" * 3000 + ")" * 3000, "$" + "9," * 2000, "-" * 4000]
    lines = ["Invoice No: " + "A1" * 3000, "Date: " + "1/" * 3000, "Total " + "9," * 3000] + evil
    lines += ["Total " + "1,234" * 800] * 50 + ["word " * 500] * 100
    start = time.perf_counter()
    extract_with_rules(page_from_lines(lines), "en_US")
    assert time.perf_counter() - start < 2.0


def test_misread_quantity_column_lowers_item_confidence() -> None:
    lines = [
        "Description Qty Unit Price Amount",
        "Website hosting Bh 48.96 146.88",
        "Desk lamp 1 56.09 56.09",
    ]
    items = extract_with_rules(page_from_lines(lines), "en_US").line_items
    assert items[0].confidence < 0.6 <= items[1].confidence
    assert items[0].amount == D("146.88")  # amount still parsed; description is flagged, not fixed


def test_total_including_vat_is_total_not_tax() -> None:
    lines = ["Subtotal 100.00", "VAT 19% 19.00", "Total incl. VAT 119.00"]
    r = extract_with_rules(page_from_lines(lines), "en_GB")
    assert (r.subtotal.value, r.tax.value, r.total.value) == (D("100.00"), D("19.00"), D("119.00"))
    de = extract_with_rules(page_from_lines(["Gesamtbetrag inkl. MwSt. 119,00"]), "de_DE")
    assert de.total.value == D("119.00") and de.tax.value is None


def test_prose_line_does_not_become_total() -> None:
    lines = ["Total 100.00", "Total due within 30 days of invoice date"]
    assert extract_with_rules(page_from_lines(lines), "en_US").total.value == D("100.00")
    assert extract_with_rules(page_from_lines(["Total 100 EUR"]), "en_US").total.value == D("100")
