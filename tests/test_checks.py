"""The "8 of 9 checks passed" summary: a check counts only if it really ran, and no problem is ever left out."""

from datetime import date
from decimal import Decimal as D

import pytest

from invoiceguard import checks
from invoiceguard.pipeline import AuditPipeline
from invoiceguard.schemas import Invoice, LineItem

SUPPLIER, BUYER = "27ABCDE1234F1Z0", "29AABCU9603R1ZJ"


def _inv(**changes) -> Invoice:
    base = dict(vendor_name="Shree Traders", vendor_gstin=SUPPLIER, buyer_gstin=BUYER, invoice_number="ST/1",
                invoice_date=date(2026, 7, 1), taxable_value=D("100"), igst=D("18"), grand_total=D("118"),
                line_items=[LineItem(description="Rice", quantity=D("1"), unit_price=D("100"), amount=D("100"))])
    return Invoice(**base | changes)


def _status(found: list[checks.Check]) -> dict[str, str]:
    return {c.name: c.status for c in found}


def test_checks_that_could_not_run_are_not_counted_as_passed():
    found = checks.summarize(_inv(), {"issues": [], "qr_status": "absent"})
    status, n = _status(found), checks.counts(found)
    for name in ("Same values in the e-invoice QR", "Usual price for this supplier", "Billed to your company",
                 "All pages belong to one invoice"):
        assert status[name] == checks.SKIPPED
    assert status["Total adds up"] == status["Quantity x rate = amount"] == checks.PASSED
    assert (n["passed"], n["skipped"], n["ran"]) == (9, 4, 9)
    assert all(c.detail for c in found if c.status == checks.SKIPPED)  # every one says why


def test_optional_checks_count_once_they_ran():
    found = checks.summarize(_inv(), {"issues": [], "qr_status": "decoded", "ran": ["prices", "buyer", "pages"]})
    assert checks.counts(found) == {"passed": 13, "warning": 0, "failed": 0, "skipped": 0, "ran": 13}


def test_an_empty_invoice_passes_nothing():
    found = checks.summarize(Invoice(), {"issues": [{"code": "MISSING_FIELD", "severity": "warning", "message": "no total"}]})
    assert [c.name for c in found if c.status == checks.PASSED] == []
    assert _status(found)["Required fields found"] == checks.WARNING


def test_duplicate_check_needs_something_to_compare():
    def status(**values):
        return _status(checks.summarize(Invoice(**values), {"issues": []}))["Not a duplicate"]

    assert status(vendor_name="Shree Traders", invoice_number="A-1") == checks.SKIPPED
    assert status(invoice_number="A-1", grand_total=D("118")) == checks.SKIPPED  # no supplier
    assert status(vendor_name="Shree Traders", invoice_number="A-1", grand_total=D("118")) == checks.PASSED


def test_problems_are_put_on_the_right_check():
    found = checks.summarize(_inv(), {"issues": [
        {"code": "TOTAL_MISMATCH", "severity": "error", "message": "Expected 118", "field": "grand_total"},
        {"code": "INVALID_GSTIN", "severity": "error", "message": "bad", "field": "buyer_gstin"},
        {"code": "PAGES_DISAGREE", "severity": "warning", "message": "one"},
        {"code": "PAGES_DISAGREE", "severity": "warning", "message": "two"}]})
    status = _status(found)
    assert status["Total adds up"] == status["Buyer GSTIN is valid"] == checks.FAILED
    assert status["Supplier GSTIN is valid"] == checks.PASSED
    pages = next(c for c in found if c.name == "All pages belong to one invoice")
    assert pages.status == checks.WARNING and pages.detail == "one; two"  # two findings, one check


def test_unknown_problem_codes_are_still_counted():
    found = checks.summarize(_inv(), {"issues": [{"code": "NEW_RULE", "severity": "error", "message": "m"},
                                                 {"code": "OTHER", "severity": "warning"}]})
    n = checks.counts(found)
    assert (n["failed"], n["warning"]) == (1, 1) and _status(found)["New rule"] == checks.FAILED


@pytest.fixture()
def pipeline(tmp_path):
    return AuditPipeline(model_dir=tmp_path / "no-model", db_path=tmp_path / "t.db", use_model=False)


def test_pipeline_says_which_optional_checks_ran(pipeline):
    def ran(inv):
        return pipeline.check(inv, qr=None, ocr_text="")[3]

    assert ran(_inv()) == []
    pipeline.store.set_setting("company_gstin", BUYER)
    assert ran(_inv()) == ["buyer"] and ran(_inv(buyer_gstin=None)) == []
    for i in range(3):  # three approved prices for the same item from the same supplier
        pipeline.store.set_status(pipeline.store.add(f"{i}.png", _inv(invoice_number=f"OLD/{i}"), {}, ""), "approved")
    assert ran(_inv(invoice_number="ST/9")) == ["buyer", "prices"]
    # The summary must agree with the price rule itself: a price ten times higher is reported, not skipped.
    dear = _inv(line_items=[LineItem(description="Rice", quantity=D("1"), unit_price=D("1000"), amount=D("1000"))])
    issues, _, anomalies, names = pipeline.check(dear, qr=None, ocr_text="")
    assert "prices" in names and len(anomalies) == 1 and "PRICE_ANOMALY" in {i.code for i in issues}


def test_saved_corrections_keep_the_list_of_checks(pipeline):
    pipeline.store.set_setting("company_gstin", BUYER)
    i = pipeline.store.add("a.png", _inv(), {"issues": []}, "")
    assert pipeline.save_corrections(i, _inv())["ran"] == ["buyer"]
    assert pipeline.store.get(i)["result"]["ran"] == ["buyer"]
