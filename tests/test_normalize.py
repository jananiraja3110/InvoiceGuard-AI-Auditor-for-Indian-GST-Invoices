from datetime import date
from decimal import Decimal as D

import pytest

from invoiceguard.extraction.normalize import normalize_gstin, normalize_invoice_number, parse_amount, parse_date
from invoiceguard.validation.gstin import gstin_checksum


@pytest.mark.parametrize("text,expected", [
    ("1,23,456.78", D("123456.78")), ("Rs.1,234.50", D("1234.50")), ("12345.6", D("12345.60")),
    ("₹ 99.00", D("99.00")), ("1.234.56", D("1234.56")), ("abc", None), ("", None), (None, None),
    # usual on Indian invoices: units after a quantity, "/-" after an amount
    ("10 Nos", D("10")), ("5 PCS", D("5")), ("2KGS", D("2")), ("12 Box.", D("12")), ("500/-", D("500")), ("Rs.5,000/-", D("5000")),
    ("1O0.5O", D("100.50")), ("S0.00", D("50")), ("5OO", D("500")),  # but letters that OCR confuses with digits stay digits
    ("1 234.50", D("1234.50")), ("124.17 1,241.70", None), ("-50.00", D("-50")),  # two numbers are never joined into one
])
def test_parse_amount(text, expected):
    assert parse_amount(text) == expected


@pytest.mark.parametrize("text", ["10/07/2026", "10-07-2026", "10.07.2026", "2026-07-10", "10-Jul-2026", "10 Jul 2026",
                                  "10Jul2026", "10 / 07 / 2026"])
def test_parse_date_formats(text):
    assert parse_date(text) == date(2026, 7, 10)


def test_parse_date_rejects_garbage():
    assert parse_date("Due soon") is None
    assert parse_date("99/99/2026") is None


def _gstin(base="27ABCDE1234F1Z"):
    return base + gstin_checksum(base)


def test_gstin_valid_passes_unchanged():
    g = _gstin()
    assert normalize_gstin(g) == (g, False)
    assert normalize_gstin("GSTIN:" + g)[0] == g


def test_gstin_repairs_typed_positions():
    g = _gstin()
    assert g[7] == "1"
    ocr = g[:7] + "I" + g[8:]  # digit 1 read as letter I in a digit-only position
    assert normalize_gstin(ocr) == (g, True)


def test_gstin_repairs_check_character_lookalike():
    for base in ("27ABCDE1234F1Z", "29PQRSX9876K2Z", "07LMNOP4321Q1Z"):
        g = base + gstin_checksum(base)
        swap = {"0": "O", "O": "0", "1": "I", "I": "1", "5": "S", "S": "5", "8": "B", "B": "8", "2": "Z", "Z": "2"}
        if g[14] in swap:
            assert normalize_gstin(g[:14] + swap[g[14]]) == (g, True)


def test_gstin_does_not_invent_a_fix_for_a_same_type_typo():
    g = _gstin()
    bad = g[:3] + ("B" if g[3] != "B" else "C") + g[4:]  # letter replaced by another letter
    value, repaired = normalize_gstin(bad)
    assert not repaired and value == bad


def test_invoice_number_normalisation():
    assert normalize_invoice_number(" inv/26-27 /0042: ") == "INV/26-27/0042"
    assert normalize_invoice_number("") is None


@pytest.mark.parametrize("text,expected", [
    ("Dated2026-11-04", date(2026, 11, 4)), ("Dated25Oct2026", date(2026, 10, 25)), ("Dt.17/04/2026", date(2026, 4, 17)),
    ("150ct2026", date(2026, 10, 15)), ("150ct 2026", date(2026, 10, 15)), ("03 N0v 2026", date(2026, 11, 3)),
])
def test_parse_date_handles_merged_label_and_ocr_zero(text, expected):
    """OCR merges the printed label into the value and reads the O of "Oct" as a zero."""
    assert parse_date(text) == expected


@pytest.mark.parametrize("text,expected", [
    ("No.496", "496"), ("NO.26-27-0084", "26-27-0084"), ("InvoiceNo:GST/0163", "GST/0163"), ("Bo736", "B0736"),
    ("INV-0012", "INV-0012"), ("NOV-12", "NOV-12"), ("TI/26-27/757", "TI/26-27/757"),
])
def test_invoice_number_strips_merged_label(text, expected):
    assert normalize_invoice_number(text) == expected


def test_gstin_bracket_and_i_j_confusion_in_check_character():
    base = "32PBUFL4051L1Z"
    g = base + gstin_checksum(base)
    assert g[14] == "J"
    assert normalize_gstin(base + "]") == (g, True)
    assert normalize_gstin(base + "I") == (g, True)
