"""Review routing: thresholds, QR confirmation, arithmetic expansion, field confidence."""

import json
from datetime import date
from decimal import Decimal as D

from invoiceguard.extraction.assemble import LabeledWord, assemble
from invoiceguard.review import Thresholds, choose_threshold, choose_thresholds, review_fields
from invoiceguard.schemas import Invoice, Issue, Severity
from invoiceguard.validation import validate_invoice
from invoiceguard.validation.gstin import gstin_checksum
from invoiceguard.validation.qr import qr_confirmed

V = "27ABCDE1234F1Z" + gstin_checksum("27ABCDE1234F1Z")
B = "29PQRSX9876K2Z" + gstin_checksum("29PQRSX9876K2Z")


def _inv(**kw) -> Invoice:
    base = dict(vendor_name="Shree Traders", vendor_gstin=V, buyer_gstin=B, invoice_number="ST/1", invoice_date=date(2026, 7, 1),
                taxable_value=D("100.00"), igst=D("18.00"), grand_total=D("118.00"))
    base.update(kw)
    inv = Invoice(**base)
    inv.confidence = {f: 0.99 for f in base}
    return inv


def test_threshold_file_formats(tmp_path):
    assert Thresholds.load(tmp_path / "missing.json").default == 0.9
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"threshold": 0.8}))
    assert Thresholds.load(old)["vendor_gstin"] == 0.8
    new = tmp_path / "new.json"
    new.write_text(Thresholds({"invoice_number": 0.97}, 0.93).to_json(chosen_on="val"))
    t = Thresholds.load(new)
    assert t["invoice_number"] == 0.97 and t["grand_total"] == 0.93


def test_choose_threshold_stops_above_errors():
    pairs = [(0.99, True), (0.98, True), (0.97, False), (0.96, True)]
    assert choose_threshold(pairs, target=0.995) == 0.98
    assert choose_threshold([(0.9, False)], target=0.995) == 1.0  # nothing can be auto-accepted


def test_choose_thresholds_falls_back_for_rare_fields():
    pairs = {"invoice_number": [(0.9 + i / 1000, True) for i in range(40)], "cgst": [(0.5, True)] * 5}
    t = choose_thresholds(pairs, min_count=30)
    assert "cgst" not in t.per_field and t["cgst"] == t.default
    assert t["invoice_number"] == 0.9


def test_low_confidence_is_flagged_unless_the_qr_confirms_it():
    inv = _inv()
    inv.confidence["invoice_number"] = 0.5
    th = Thresholds(default=0.9)
    assert review_fields(inv, validate_invoice(inv), th) == ["invoice_number"]
    qr = {"DocNo": "ST/1"}
    assert qr_confirmed(inv, qr) == {"invoice_number"}
    assert review_fields(inv, validate_invoice(inv), th, qr_confirmed(inv, qr)) == []
    assert qr_confirmed(inv, {"DocNo": "ST/2"}) == set()


def test_total_mismatch_flags_every_amount_involved():
    inv = _inv(grand_total=D("128.00"))
    issues = validate_invoice(inv)
    assert any(i.code == "TOTAL_MISMATCH" for i in issues)
    fields = review_fields(inv, issues, Thresholds(default=0.5))
    assert {"taxable_value", "igst", "grand_total"} <= set(fields)
    assert "cgst" not in fields  # not printed, so nothing to check


def test_duplicate_and_missing_fields():
    inv = _inv(invoice_date=None)
    dup = Issue(code="DUPLICATE", message="same as #1", severity=Severity.ERROR, field="invoice_number")
    fields = review_fields(inv, validate_invoice(inv) + [dup], Thresholds(default=0.5))
    assert fields == ["invoice_date"]  # a duplicate is not a reading problem


def test_field_confidence_counts_the_ocr_score():
    words = [LabeledWord("INV/7", (0, 0, 50, 10), "INVOICE_NO", prob=0.99, ocr_score=0.80),
             LabeledWord("Acme", (0, 20, 40, 30), "VENDOR_NAME", prob=0.99, ocr_score=1.0),
             LabeledWord("Traders", (45, 20, 90, 30), "VENDOR_NAME", prob=0.90, ocr_score=0.95)]
    inv = assemble(words)
    assert inv.invoice_number == "INV/7" and inv.confidence["invoice_number"] == round(0.99 * 0.80, 4)
    assert inv.vendor_name == "Acme Traders" and inv.confidence["vendor_name"] == round(0.90 * 0.95, 4)
