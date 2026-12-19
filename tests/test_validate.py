from decimal import Decimal as D

from ocr_extractor.schema import LineItem
from ocr_extractor.validate import validate_arithmetic

TOL = D("0.02")


def item(amount: str, qty: str | None = None, unit: str | None = None) -> LineItem:
    return LineItem(
        description="x",
        quantity=D(qty) if qty else None,
        unit_price=D(unit) if unit else None,
        amount=D(amount),
        confidence=0.9,
    )


def codes(*args) -> set[str]:  # type: ignore[no-untyped-def]
    return {i.code for i in validate_arithmetic(*args, TOL)}


def test_consistent_invoice_has_no_warnings() -> None:
    assert codes([item("10.00"), item("5.50")], D("15.50"), D("1.55"), D("17.05")) == set()


def test_subtotal_mismatch_flagged_not_fixed() -> None:
    issues = validate_arithmetic([item("10.00")], D("12.00"), D("0"), D("12.00"), TOL)
    mism = [i for i in issues if i.code == "subtotal_mismatch"]
    assert mism and mism[0].expected == "10.00" and mism[0].actual == "12.00"


def test_total_mismatch() -> None:
    assert "total_mismatch" in codes([item("10.00")], D("10.00"), D("1.00"), D("12.00"))


def test_rounding_within_tolerance() -> None:
    assert "total_mismatch" not in codes([item("10.00")], D("10.00"), D("0.33"), D("10.34"))
    assert "total_mismatch" in codes([item("10.00")], D("10.00"), D("0.33"), D("10.40"))


def test_decimal_exactness_no_float_noise() -> None:
    items = [item("0.10")] * 3
    assert "subtotal_mismatch" not in codes(items, D("0.30"), D("0"), D("0.30"))


def test_negative_credit_lines_sum() -> None:
    got = codes([item("100.00"), item("-25.00")], D("75.00"), D("7.50"), D("82.50"))
    assert "negative_line_items" in got and "subtotal_mismatch" not in got
    assert "total_mismatch" not in got


def test_negative_total_credit_note() -> None:
    assert "negative_total" in codes([item("-20.00")], D("-20.00"), None, D("-20.00"))


def test_missing_tax_equal_total_is_info() -> None:
    issues = validate_arithmetic([item("10.00")], D("10.00"), None, D("10.00"), TOL)
    assert {i.code: i.severity for i in issues}["tax_missing"] == "info"


def test_missing_tax_but_total_differs_is_error() -> None:
    issues = validate_arithmetic([item("10.00")], D("10.00"), None, D("12.00"), TOL)
    assert {i.code: i.severity for i in issues}["total_mismatch_tax_missing"] == "error"


def test_missing_total_and_subtotal() -> None:
    got = codes([item("10.00")], None, None, None)
    assert {"total_missing", "subtotal_missing"} <= got


def test_no_items_flagged() -> None:
    assert "no_line_items" in codes([], D("1"), D("0"), D("1"))


def test_line_level_math() -> None:
    assert "line_amount_mismatch" in codes([item("10.00", "2", "4.00")], D("10"), D("0"), D("10"))
    assert "line_amount_mismatch" not in codes([item("8.00", "2", "4.00")], D("8"), D("0"), D("8"))


def test_falls_back_to_items_sum_without_subtotal() -> None:
    assert "total_mismatch" in codes([item("10.00")], None, D("1.00"), D("20.00"))
