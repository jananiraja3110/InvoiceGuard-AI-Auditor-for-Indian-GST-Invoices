"""Streamlit review UI renders headlessly (rules extractor, temporary database)."""

from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from invoiceguard.schemas import Invoice, LineItem
from invoiceguard.storage import Store

APP = str(Path(__file__).resolve().parents[1] / "src" / "invoiceguard" / "ui" / "app.py")


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "no-model"))
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "ui.db"))
    st.cache_resource.clear()  # the pipeline is cached per process; start from this test's database
    yield tmp_path
    st.cache_resource.clear()


def test_ui_renders_empty(env):
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert at.title[0].value == "InvoiceGuard"
    assert any("Extractor:** rules" in m.value for m in at.sidebar.markdown)
    assert any("No invoices yet" in i.value for i in at.info)


def test_ui_lists_stored_invoices(env):
    inv = Invoice(vendor_name="Shree Traders", vendor_gstin="27ABCDE1234F1Z5", invoice_number="ST/001",
                  invoice_date=date(2026, 7, 1), taxable_value=Decimal("100.00"), igst=Decimal("18.00"),
                  grand_total=Decimal("118.00"),
                  line_items=[LineItem(description="Rice", quantity=Decimal("1"), unit_price=Decimal("100"), amount=Decimal("100"))])
    Store(env / "ui.db").add("a.png", inv, {"issues": [{"code": "X", "message": "m", "severity": "warning", "field": None}]}, "")
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    df = at.dataframe[0].value
    assert list(df["invoice_no"]) == ["ST/001"] and int(df["warnings"][0]) == 1
