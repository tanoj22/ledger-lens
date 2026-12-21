from decimal import Decimal as D

import pytest

from core.numbers import detect_unit_multiplier, digits_of, parse_number, scale_word


@pytest.mark.parametrize("text,value,decimals", [
    ("$1,234.56", D("1234.56"), 2),
    ("1234.56", D("1234.56"), 2),
    ("(1,234)", D("-1234"), 0),
    ("($1,234.50)", D("-1234.50"), 2),
    ("-1,234", D("-1234"), 0),
    ("\u22121,234", D("-1234"), 0),
    ("1,234-", D("-1234"), 0),
    ("-$45.00", D("-45.00"), 2),
    ("$-45.00", D("-45.00"), 2),
    ("12%", D("12"), 0),
    ("8.25%", D("8.25"), 2),
    ("4.2 billion", D("4200000000"), 1),
    ("$4.2B", D("4200000000"), 1),
    ("3M", D("3000000"), 0),
    ("€1.234,56", D("1234.56"), 2),
    ("£999", D("999"), 0),
    ("₹12,34,567", None, None),  # Indian grouping not supported: refused, not guessed
    ("12,345,678", D("12345678"), 0),
    ("1.234.567", D("1234567"), 0),
    ("0.125", D("0.125"), 3),
    (".50", D("0.50"), 2),
    ("2024", D("2024"), 0),
    ("540.00", D("540.00"), 2),
])
def test_formats(text, value, decimals):
    p = parse_number(text)
    if value is None:
        assert p is None
    else:
        assert p is not None and p.value == value and p.decimals == decimals
        assert isinstance(p.value, D)


def test_currency_and_percent_flags():
    assert parse_number("$5").currency == "USD"
    assert parse_number("€5").currency == "EUR"
    assert parse_number("1.234,56 €").currency == "EUR"
    assert parse_number("₹500").currency == "INR"
    assert parse_number("12%").is_percent
    assert parse_number("12").currency is None


@pytest.mark.parametrize("text,value", [("1.234", D("1.234")), ("1,5", D("1.5")),
                                        ("12,34", D("12.34"))])
def test_ambiguous_parsed_as_written_and_flagged(text, value):
    p = parse_number(text)
    assert p.value == value and p.ambiguous_format


@pytest.mark.parametrize("text", ["1,234", "1,234.567", "0.234", "1.23", "12.5"])
def test_not_ambiguous(text):
    assert not parse_number(text).ambiguous_format


@pytest.mark.parametrize("text", ["", " ", "-", "$", "%", "abc", "INV-0042", "12/03/2024",
                                  "2024-01-15", "1,23,4", "1..2", "12.", "4.2x", "4.2m",
                                  "1,2345", "Total:", "(", "()"])
def test_not_numbers(text):
    assert parse_number(text) is None


def test_tolerance_from_precision():
    assert parse_number("$540.00").half_unit() == D("0.005")
    assert parse_number("540").half_unit() == D("0.5")
    assert parse_number("4,213").half_unit(D(10) ** 6) == D("500000")
    # "$4.2 billion" is rounded to 0.1 billion: half unit is 50 million.
    assert parse_number("$4.2B").half_unit() == D("50000000")


@pytest.mark.parametrize("text,mult", [
    ("(in millions)", D(10) ** 6),
    ("($ in millions, except per share data)", D(10) ** 6),
    ("Amounts in thousands", D(10) ** 3),
    ("(In Billions)", D(10) ** 9),
    ("Income statement", None),
])
def test_unit_header(text, mult):
    assert detect_unit_multiplier(text) == mult


def test_scale_word_and_digits():
    assert scale_word("billion") == D(10) ** 9
    assert scale_word("b") is None
    assert digits_of("$1,234.50") == "123450"
