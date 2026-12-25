"""Streamlit app renders headlessly (rules extractor, temporary database): every page, review and payment flow."""

from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from invoiceguard.schemas import Invoice, LineItem
from invoiceguard.storage import Store

APP = str(Path(__file__).resolve().parents[1] / "src" / "invoiceguard" / "ui" / "app.py")
PAGES = ["dashboard", "scan", "review", "invoices", "payments", "suppliers", "gst", "settings"]


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "no-model"))
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "ui.db"))
    st.cache_resource.clear()  # the pipeline is cached per process; start from this test's database
    yield tmp_path
    st.cache_resource.clear()


def _inv(number="ST/001", d=date(2026, 7, 1)):
    return Invoice(vendor_name="Shree Traders", vendor_gstin="27ABCDE1234F1Z0", invoice_number=number, invoice_date=d,
                   taxable_value=Decimal("100.00"), igst=Decimal("18.00"), grand_total=Decimal("118.00"),
                   line_items=[LineItem(description="Rice", quantity=Decimal("1"), unit_price=Decimal("100"),
                                        amount=Decimal("100"))])


def _app(page=None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120).run()
    if page:
        at.switch_page(f"app_pages/{page}.py").run()
    assert not at.exception, at.exception
    return at


def test_every_page_renders_empty(env):
    at = _app()
    assert at.title[0].value == "Dashboard"
    for page in PAGES:
        _app(page)


def test_every_page_renders_with_data(env):
    s = Store(env / "ui.db")
    a = s.add("a.png", _inv(), {"issues": [{"code": "X", "message": "m", "severity": "warning", "field": None}]}, "")
    b = s.add("b.png", _inv("ST/002", date.today() - timedelta(days=45)), {"issues": []}, "")
    s.add("c.png", _inv("ST/003"), {"issues": []}, "")
    s.set_status(a, "approved")
    s.set_status(b, "approved")
    s.mark_paid(a, date.today(), "UPI", "r1")
    for page in PAGES:
        _app(page)
    at = _app("invoices")
    df = at.dataframe[0].value
    assert set(df["invoice_no"]) == {"ST/001", "ST/002", "ST/003"} and int(df[df.invoice_no == "ST/001"]["warnings"].iloc[0]) == 1
    at.text_input(key="inv_search").set_value("st/002").run()
    assert list(at.dataframe[0].value["invoice_no"]) == ["ST/002"]


def test_review_approve_then_pay(env):
    s = Store(env / "ui.db")
    i = s.add("a.png", _inv(), {"issues": [], "review_fields": ["grand_total"]}, "")
    at = _app("review")
    at.text_input(key=f"f_{i}_vendor_name").set_value("Shree Traders Pvt Ltd")
    next(b for b in at.button if b.label == "Save and approve").click().run()
    assert not at.exception
    row = s.get(i)
    assert row["status"] == "approved" and row["invoice"].vendor_name == "Shree Traders Pvt Ltd"

    at = _app("payments")
    assert any("118.00" in m.value for m in at.metric)
    next(b for b in at.button if b.label == "Pay").click().run()
    next(b for b in at.button if b.label == "Mark as paid").click().run()
    assert not at.exception
    assert s.get(i)["payment_status"] == "paid"


def test_settings_rejects_bad_gstin(env):
    at = _app("settings")
    at.text_input[1].set_value("27ABCDE1234F1Z9")  # wrong check digit
    at.button[0].click().run()
    assert at.error and Store(env / "ui.db").get_setting("company_gstin") == ""
    at.text_input[1].set_value("27ABCDE1234F1Z0")  # valid check digit
    at.button[0].click().run()
    assert not at.exception and Store(env / "ui.db").get_setting("company_gstin") == "27ABCDE1234F1Z0"


def _click(at, label):
    next(b for b in at.button if b.label == label).click().run()
    assert not at.exception, at.exception


def test_approval_needs_a_tick_when_problems_remain(env):
    s = Store(env / "ui.db")
    i = s.add("a.png", _inv(), {"issues": []}, "")
    at = _app("review")
    at.text_input(key=f"f_{i}_grand_total").set_value("999")  # now the total does not add up
    _click(at, "Save and approve")
    row = s.get(i)
    assert row["status"] == "pending" and row["invoice"].grand_total == Decimal("999")  # saved, not approved
    assert any("not approved" in w.value for w in at.warning)
    at.checkbox(key=f"override_{i}").check()
    _click(at, "Save and approve")
    assert s.get(i)["status"] == "approved"


def test_unreadable_amount_is_not_saved(env):
    s = Store(env / "ui.db")
    i = s.add("a.png", _inv(), {"issues": []}, "")
    at = _app("review")
    at.text_input(key=f"f_{i}_grand_total").set_value("one hundred")  # words, not a number
    _click(at, "Save and approve")
    assert any("could not be understood" in e.value for e in at.error)
    row = s.get(i)
    assert row["status"] == "pending" and row["invoice"].grand_total == Decimal("118.00")


def test_move_approved_invoice_back_to_review(env):
    s = Store(env / "ui.db")
    i = s.add("a.png", _inv(), {"issues": []}, "")
    s.set_status(i, "approved")
    s.mark_paid(i, date.today(), "UPI", "r1")
    at = _app("invoices")
    _click(at, "Move back to review")
    row = s.get(i)
    assert row["status"] == "pending" and row["payment_status"] == "unpaid" and row["paid_on"] is None


def test_pdf_pages_can_be_shown(tmp_path):
    import fitz

    from invoiceguard.ui.common import page_count, page_image

    doc = fitz.open()
    for text in ("page one", "page two"):
        doc.new_page().insert_text((72, 72), text)
    data = doc.tobytes()
    assert page_count(data, "x.pdf") == 2 and page_count(b"not a pdf", "x.jpg") == 1
    assert page_image(data, "x.pdf", 1).size == page_image(data, "x.pdf", 0).size
    assert page_image(b"garbage", "x.png") is None
