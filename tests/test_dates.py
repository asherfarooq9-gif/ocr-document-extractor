from datetime import date

from ocr_extractor.parsing.dates import find_date, parse_numeric_date


def test_locale_decides_ambiguous_order() -> None:
    us = parse_numeric_date("03/04/2024", "en_US")
    gb = parse_numeric_date("03/04/2024", "en_GB")
    assert us and us.value == date(2024, 3, 4) and us.ambiguous
    assert gb and gb.value == date(2024, 4, 3) and gb.ambiguous


def test_unambiguous_forms() -> None:
    assert parse_numeric_date("25/12/2024", "en_US").value == date(2024, 12, 25)  # type: ignore[union-attr]
    assert parse_numeric_date("2024-03-04", "de_DE").ambiguous is False  # type: ignore[union-attr]
    assert parse_numeric_date("05.08.2025", "de_DE").value == date(2025, 8, 5)  # type: ignore[union-attr]
    assert parse_numeric_date("5/5/2024", "en_US").ambiguous is False  # type: ignore[union-attr]


def test_invalid_dates_rejected() -> None:
    for tok in ["31/02/2024", "2024-13-01", "99/99/9999", "1/2", "a/b/c", "1/1/1800", "1.2.3.4"]:
        assert parse_numeric_date(tok, "en_US") is None


def test_textual_dates() -> None:
    got = find_date(["Issue", "date:", "1", "July", "2024"], "en_GB")
    assert got and got[0].value == date(2024, 7, 1)
    got = find_date(["Date", "March", "5,", "2024"], "en_US")
    assert got and got[0].value == date(2024, 3, 5)
    got = find_date(["12-Mar-2024"], "en_US")
    assert got and got[0].value == date(2024, 3, 12)


def test_no_date() -> None:
    assert find_date(["Total", "12.00"], "en_US") is None
