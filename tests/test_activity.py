"""The activity log: every step of an invoice is written down once, with what changed."""

import sqlite3
from datetime import date
from decimal import Decimal as D

import pytest

from invoiceguard.schemas import Invoice
from invoiceguard.storage import Store

RESULT = {"issues": [{"code": "X", "severity": "error"}, {"code": "Y", "severity": "warning"}]}


def _inv(**changes) -> Invoice:
    base = dict(vendor_name="Shree Traders", vendor_gstin="27ABCDE1234F1Z0", invoice_number="ST/1",
                invoice_date=date(2026, 7, 1), taxable_value=D("100"), igst=D("18"), grand_total=D("118"))
    return Invoice(**base | changes)


@pytest.fixture()
def store(tmp_path):
    return Store(tmp_path / "t.db")


def _kinds(store, i):
    return [e["kind"] for e in store.events(i)]


def test_every_step_is_logged_in_order(store):
    i = store.add("a.png", _inv(), RESULT, "")
    store.update(i, _inv(grand_total=D("120")), {"issues": []})
    store.add_note(i, "  asked the supplier  ")
    store.set_status(i, "approved")
    store.set_due_date(i, date(2026, 9, 1))
    store.mark_paid(i, date(2026, 8, 1), "UPI", "r1")
    store.mark_unpaid(i)
    store.mark_paid(i, date(2026, 8, 2))
    store.set_status(i, "pending")
    store.set_status(i, "rejected")
    log = store.events(i)
    assert [e["kind"] for e in log] == ["checked", "corrected", "note", "approved", "due_date", "paid", "unpaid", "paid",
                                        "reopened", "rejected"]
    by = {e["kind"]: e["detail"] for e in log}
    assert by["checked"] == {"errors": 1, "warnings": 1}
    assert by["corrected"] == {"changes": {"grand_total": ["118", "120"]}, "errors": 0, "warnings": 0}
    assert by["note"] == {"text": "asked the supplier"}
    assert by["due_date"] == {"due_date": "2026-09-01"}
    assert log[5]["detail"] == {"paid_on": "2026-08-01", "mode": "UPI", "reference": "r1"}
    assert by["reopened"] == {"payment_cleared": True}  # the payment was removed, and the log says so
    assert all(e["at"].endswith("+00:00") for e in log)


def test_nothing_is_logged_when_nothing_changed(store):
    i = store.add("a.png", _inv(), {}, "")
    store.update(i, _inv(grand_total=D("118.00")), {"issues": []})  # the same amount written differently
    store.set_status(i, "pending")
    store.set_due_date(i, date(2026, 7, 31))  # the due date it already has (30 days)
    store.mark_unpaid(i)
    store.add_note(i, "   ")
    assert _kinds(store, i) == ["checked"]


def test_all_events_newest_first_and_deleted_with_the_invoice(store):
    a, b = store.add("a.png", _inv(), {}, ""), store.add("b.png", _inv(invoice_number="ST/2"), {}, "")
    store.set_status(a, "approved")
    assert [(e["invoice_id"], e["kind"]) for e in store.events()] == [(a, "approved"), (b, "checked"), (a, "checked")]
    assert len(store.events(limit=1)) == 1
    store.delete(a)
    assert store.events(a) == [] and [e["invoice_id"] for e in store.events()] == [b]


def test_database_from_before_the_log_still_opens(tmp_path):
    path = tmp_path / "old.db"
    i = Store(path).add("a.png", _inv(), {}, "")
    with sqlite3.connect(path) as c:
        c.execute("DROP TABLE events")
    store = Store(path)
    assert store.get(i)["invoice"].invoice_number == "ST/1" and store.events(i) == []
    store.set_status(i, "approved")
    assert _kinds(store, i) == ["approved"]
