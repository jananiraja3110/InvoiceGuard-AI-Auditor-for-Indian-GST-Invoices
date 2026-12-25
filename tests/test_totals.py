from datetime import date
from decimal import Decimal as D

from invoiceguard.schemas import Invoice, LineItem
from invoiceguard.validation.gstin import gstin_checksum
from invoiceguard.validation.totals import validate_invoice


def _gstin(state: str) -> str:
    base = f"{state}ABCDE1234F1Z"
    return base + gstin_checksum(base)


def _invoice(**overrides) -> Invoice:
    data = dict(
        vendor_gstin=_gstin("27"),
        buyer_gstin=_gstin("27"),
        invoice_number="INV/26-27/0042",
        invoice_date=date(2026, 7, 10),
        line_items=[LineItem(description="Rice 25kg", quantity=D("2"), unit_price=D("1000"), amount=D("2000"))],
        taxable_value=D("2000"),
        cgst=D("50"),
        sgst=D("50"),
        grand_total=D("2100"),
    )
    data.update(overrides)
    return Invoice(**data)


def codes(inv: Invoice) -> set[str]:
    return {i.code for i in validate_invoice(inv)}


def test_clean_invoice_has_no_issues():
    assert codes(_invoice()) == set()


def test_wrong_grand_total():
    assert "TOTAL_MISMATCH" in codes(_invoice(grand_total=D("2500")))


def test_line_mismatch():
    bad = [LineItem(description="x", quantity=D("2"), unit_price=D("1000"), amount=D("1500"))]
    assert "LINE_MISMATCH" in codes(_invoice(line_items=bad))


def test_igst_and_cgst_together():
    assert "GST_TYPE_CONFLICT" in codes(_invoice(igst=D("100"), grand_total=D("2200")))


def test_inter_state_should_use_igst():
    assert "WRONG_GST_TYPE" in codes(_invoice(buyer_gstin=_gstin("29")))


def test_missing_required_fields_are_reported():
    assert {"MISSING_FIELD"} <= codes(_invoice(invoice_number=None, invoice_date=None))


def test_ocr_repaired_gstin_is_shown_to_reviewer():
    assert "OCR_REPAIRED" in codes(_invoice(repaired_fields=["vendor_gstin"]))


def test_missing_tax_line_is_caught_by_total_check():
    assert "TOTAL_MISMATCH" in codes(_invoice(cgst=None, sgst=None))


def test_invalid_gstin_flagged():
    assert "INVALID_GSTIN" in codes(_invoice(vendor_gstin="27ABCDE1234F1Z0" if _gstin("27")[-1] != "0" else "27ABCDE1234F1Z1"))
