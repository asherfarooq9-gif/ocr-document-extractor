from decimal import Decimal

import pytest

from ocr_extractor.parsing.money import detect_currency, parse_money


@pytest.mark.parametrize(
    ("token", "locale", "expected"),
    [
        ("$1,234.50", "en_US", "1234.50"),
        ("1,234,567.89", "en_GB", "1234567.89"),
        ("1.234,50", "de_DE", "1234.50"),
        ("€1.234,50", "de_DE", "1234.50"),
        ("-3,50", "fr_FR", "-3.50"),
        ("(25.00)", "en_US", "-25.00"),
        ("12.00-", "en_US", "-12.00"),
        ("0.99", "en_US", "0.99"),
        ("1234.56", "en_US", "1234.56"),
        ("EUR12.00", "en_US", "12.00"),
    ],
)
def test_valid(token: str, locale: str, expected: str) -> None:
    m = parse_money(token, locale)
    assert m is not None and m.amount == Decimal(expected)


@pytest.mark.parametrize(
    "token", ["", "abc", "1,23", "12,34,567", "1234,567", "12.", "--5", "1.2.3", "$", "1e5", "x" * 100]
)
def test_invalid_en_us(token: str) -> None:
    assert parse_money(token, "en_US") is None


def test_locale_changes_meaning() -> None:
    en, de = parse_money("1,234", "en_US"), parse_money("1,234", "de_DE")
    assert en and en.amount == 1234
    assert de and de.amount == Decimal("1.234")


def test_unknown_locale_rejected() -> None:
    assert parse_money("1.00", "xx_XX") is None


def test_currency_detection() -> None:
    assert parse_money("£5.00", "en_GB").currency == "GBP"  # type: ignore[union-attr]
    assert detect_currency("USD") == "USD"
    assert detect_currency("hello") is None
