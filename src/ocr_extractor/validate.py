"""Arithmetic validation. It FLAGS inconsistencies and never edits the extracted numbers:
a silently "fixed" total is worse than a visible mismatch, because OCR errors and real
invoice errors look identical from here.

Tolerance is an absolute amount (default 0.02 in the invoice currency): enough for
cent-level rounding of a few lines, small enough that a misread digit is still caught.
"""

from __future__ import annotations

from decimal import Decimal

from ocr_extractor.schema import Issue, LineItem


def _close(a: Decimal, b: Decimal, tol: Decimal) -> bool:
    return abs(a - b) <= tol


def validate_arithmetic(
    line_items: list[LineItem],
    subtotal: Decimal | None,
    tax: Decimal | None,
    total: Decimal | None,
    tolerance: Decimal,
) -> list[Issue]:
    issues: list[Issue] = []

    for idx, item in enumerate(line_items):
        if item.quantity is not None and item.unit_price is not None:
            expected = item.quantity * item.unit_price
            if not _close(expected, item.amount, tolerance):
                issues.append(
                    Issue(
                        code="line_amount_mismatch",
                        severity="warning",
                        message=f"Line {idx + 1}: quantity x unit price differs from amount.",
                        expected=str(expected),
                        actual=str(item.amount),
                    )
                )

    items_sum = sum((i.amount for i in line_items), Decimal(0))
    if any(i.amount < 0 for i in line_items):
        issues.append(Issue(code="negative_line_items", severity="info", message="Contains credit lines."))

    if line_items and subtotal is not None and not _close(items_sum, subtotal, tolerance):
        issues.append(
            Issue(
                code="subtotal_mismatch",
                severity="error",
                message="Line items do not sum to the subtotal.",
                expected=str(items_sum),
                actual=str(subtotal),
            )
        )
    if not line_items:
        issues.append(Issue(code="no_line_items", severity="warning", message="No line items were found."))
    if subtotal is None:
        issues.append(Issue(code="subtotal_missing", severity="warning", message="Subtotal not found."))

    base = subtotal if subtotal is not None else (items_sum if line_items else None)
    if total is None:
        issues.append(Issue(code="total_missing", severity="error", message="Total not found."))
    elif base is not None:
        if tax is not None:
            if not _close(base + tax, total, tolerance):
                issues.append(
                    Issue(
                        code="total_mismatch",
                        severity="error",
                        message="Subtotal + tax does not equal the total.",
                        expected=str(base + tax),
                        actual=str(total),
                    )
                )
        elif _close(base, total, tolerance):
            issues.append(
                Issue(
                    code="tax_missing",
                    severity="info",
                    message="No tax found; total equals subtotal (tax-free or tax not detected).",
                )
            )
        else:
            issues.append(
                Issue(
                    code="total_mismatch_tax_missing",
                    severity="error",
                    message="Total differs from subtotal but no tax amount was found.",
                    expected=str(base),
                    actual=str(total),
                )
            )
    if total is not None and total < 0:
        issues.append(
            Issue(code="negative_total", severity="info", message="Total is negative (credit note?).")
        )
    return issues
