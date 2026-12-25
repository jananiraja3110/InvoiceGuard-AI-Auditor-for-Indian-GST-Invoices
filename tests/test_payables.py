"""Storage migration, payments, settings, documents, and the accounts-payable summaries."""

import sqlite3
from datetime import date
from decimal import Decimal

import pytest

from invoiceguard import payables
from invoiceguard.schemas import Invoice
from invoiceguard.storage import Store

A, B = "27ABCDE1234F1Z5", "29AABCU9603R1ZM"


def _inv(vendor="Shree Traders", gstin=A, number="INV/1", d=date(2026, 7, 10), total="1180", tax="180"):
    t = Decimal(total)
    return Invoice(vendor_name=vendor, vendor_gstin=gstin, buyer_gstin=B, invoice_number=number, invoice_date=d,
                   taxable_value=t - Decimal(tax), cgst=Decimal(tax) / 2, sgst=Decimal(tax) / 2, grand_total=t)


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "t.db")


def test_old_database_is_migrated_and_keeps_rows(tmp_path):
    path = tmp_path / "old.db"
    c = sqlite3.connect(path)
    c.executescript("""CREATE TABLE invoices (id INTEGER PRIMARY KEY AUTOINCREMENT, file_name TEXT NOT NULL,
        created_at TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending', vendor_gstin TEXT, vendor_name TEXT,
        invoice_number TEXT, invoice_date TEXT, grand_total TEXT, invoice_json TEXT NOT NULL, result_json TEXT NOT NULL,
        ocr_text TEXT NOT NULL DEFAULT '');""")
    c.execute("INSERT INTO invoices (file_name, created_at, status, invoice_json, result_json) VALUES (?,?,?,?,?)",
              ("a.png", "2026-07-10T00:00:00", "approved", _inv().model_dump_json(), "{}"))
    c.commit()
    c.close()
    s = Store(path)
    row = s.get(1)
    assert row["file_name"] == "a.png" and row["status"] == "approved"
    assert row["payment_status"] == "unpaid" and row["due_date"] is None
    s.mark_paid(1, date(2026, 8, 1), "NEFT", "UTR1")
    assert s.get(1)["payment_status"] == "paid"


def test_due_date_from_terms_and_only_approved_can_be_paid(store):
    store.set_setting("payment_terms_days", "15")
    i = store.add("a.png", _inv(), {}, "")
    assert store.get(i)["due_date"] == "2026-07-25"
    with pytest.raises(ValueError):
        store.mark_paid(i, date(2026, 7, 20))
    with pytest.raises(KeyError):
        store.mark_paid(999, date(2026, 7, 20))
    store.set_status(i, "approved")
    store.mark_paid(i, date(2026, 7, 20), "UPI", "ref9")
    r = store.get(i)
    assert (r["payment_status"], r["paid_on"], r["payment_mode"], r["payment_ref"]) == ("paid", "2026-07-20", "UPI", "ref9")
    store.set_status(i, "pending")  # leaving approved clears the payment
    r = store.get(i)
    assert r["payment_status"] == "unpaid" and r["paid_on"] is None


def test_hand_set_due_date_survives_corrections(store):
    i = store.add("a.png", _inv(), {}, "")
    store.set_due_date(i, date(2026, 9, 1))
    store.update(i, _inv(number="INV/1-fixed"), status="approved")
    assert store.get(i)["due_date"] == "2026-09-01"
    j = store.add("b.png", _inv(d=None), {}, "")
    assert store.get(j)["due_date"] is None
    store.update(j, _inv(d=date(2026, 7, 1)))  # date corrected by the reviewer -> default due date appears
    assert store.get(j)["due_date"] == "2026-07-31"


def test_settings_validation(store):
    assert store.settings() == {"payment_terms_days": "30", "company_name": "", "company_gstin": ""}
    with pytest.raises(KeyError):
        store.set_setting("nope", "1")
    for bad in ("-1", "366", "ten", ""):
        with pytest.raises(ValueError):
            store.set_setting("payment_terms_days", bad)
    store.set_setting("company_gstin", B)
    assert store.get_setting("company_gstin") == B


def test_documents_and_delete(store):
    i = store.add("a.png", _inv(), {}, "")
    store.save_document(i, "a.png", b"\x89PNGdata")
    assert store.get_document(i) == ("a.png", b"\x89PNGdata")
    store.delete(i)
    assert store.get(i) is None and store.get_document(i) is None


def _setup(store):
    """Two suppliers: A has one paid, one overdue, one not-yet-due; B has one pending (awaiting review); one rejected."""
    ids = {}
    ids["a_paid"] = store.add("1", _inv(number="A1", d=date(2026, 5, 1), total="1000", tax="0"), {}, "")
    ids["a_overdue"] = store.add("2", _inv(number="A2", d=date(2026, 5, 20), total="2000", tax="200"), {}, "")
    ids["a_future"] = store.add("3", _inv(number="A3", d=date(2026, 7, 1), total="500.50", tax="50"), {}, "")
    ids["b_pending"] = store.add("4", _inv("Ganesh Steel", "29GGGGG1314R9Z6", "B1", total="300"), {}, "")
    ids["a_rejected"] = store.add("5", _inv(number="A4", total="99999"), {}, "")
    for k in ("a_paid", "a_overdue", "a_future"):
        store.set_status(ids[k], "approved")
    store.set_status(ids["a_rejected"], "rejected")
    store.mark_paid(ids["a_paid"], date(2026, 7, 3))
    return ids


def test_supplier_summary_counts_only_approved(store):
    _setup(store)
    today = date(2026, 7, 5)  # A2 due 2026-06-19 -> 16 days overdue; A3 due 2026-07-31
    sums = payables.supplier_summaries(store.list(), today)
    a, b = sums
    assert a.supplier == "Shree Traders"
    assert (a.approved_total, a.paid_total, a.unpaid_total, a.overdue_total) == (
        Decimal("3500.50"), Decimal("1000"), Decimal("2500.50"), Decimal("2000"))
    assert (a.unpaid_count, a.overdue_count, a.next_due) == (2, 1, date(2026, 6, 19))
    assert a.awaiting_review_count == 0
    assert b.supplier == "Ganesh Steel" and b.unpaid_total == 0
    assert (b.awaiting_review_count, b.awaiting_review_total) == (1, Decimal("300"))


def test_totals_and_aging(store):
    _setup(store)
    today = date(2026, 7, 5)
    t = payables.totals(store.list(), today)
    assert t["unpaid_total"] == Decimal("2500.50") and t["unpaid_count"] == 2
    assert t["overdue_total"] == Decimal("2000") and t["overdue_count"] == 1
    assert t["paid_this_month_total"] == Decimal("1000")
    assert t["pending_review_count"] == 1 and t["due_7_days_total"] == 0
    ag = payables.aging(store.list(), today)
    assert ag == {"Not yet due": Decimal("500.50"), "1-30 days overdue": Decimal("2000"),
                  "31-60 days overdue": 0, "Over 60 days overdue": 0}
    assert payables.aging(store.list(), date(2026, 9, 1))["Over 60 days overdue"] == Decimal("2000")


def test_gst_summary_by_month(store):
    _setup(store)
    g = {m["month"]: m for m in payables.gst_summary(store.list())}
    assert list(g) == ["2026-05", "2026-07"]
    assert g["2026-05"]["invoices"] == 2 and g["2026-05"]["total_tax"] == Decimal("200")
    assert g["2026-05"]["cgst"] == Decimal("100") and g["2026-07"]["taxable_value"] == Decimal("450.50")


def test_invoice_for_another_company_is_flagged(tmp_path):
    from invoiceguard.pipeline import AuditPipeline

    p = AuditPipeline(model_dir=tmp_path / "no-model", db_path=tmp_path / "p.db", use_model=False)
    codes = lambda: [i.code for i in p.check(_inv(), qr=None, ocr_text="")[0]]  # noqa: E731
    assert "NOT_ADDRESSED_TO_US" not in codes()  # no company GSTIN set: check is off
    p.store.set_setting("company_gstin", B)
    assert "NOT_ADDRESSED_TO_US" not in codes()
    p.store.set_setting("company_gstin", "33AAAAA0000A1Z5")
    assert "NOT_ADDRESSED_TO_US" in codes()


def test_original_is_not_flagged_when_its_copy_arrives(tmp_path):
    from invoiceguard.pipeline import AuditPipeline

    p = AuditPipeline(model_dir=tmp_path / "no-model", db_path=tmp_path / "p.db", use_model=False)
    first = p.store.add("a.png", _inv(), {}, "")
    copy = p.store.add("a-copy.pdf", _inv(), {}, "")
    assert not p.save_corrections(first, _inv(), "approved")["duplicates"]
    assert [d["other_id"] for d in p.save_corrections(copy, _inv())["duplicates"]] == [str(first)]


def test_invoice_without_gstin_joins_its_supplier(store):
    a = store.add("1", _inv(number="A1", total="100", tax="0"), {}, "")
    b = store.add("2", _inv(gstin=None, vendor="SHREE TRADERS.", number="A2", total="50", tax="0"), {}, "")
    c = store.add("3", _inv(vendor="Other Co", gstin=None, number="C1", total="7", tax="0"), {}, "")
    for i in (a, b, c):
        store.set_status(i, "approved")
    sums = payables.supplier_summaries(store.list(), date(2026, 7, 11))
    shree = next(s for s in sums if s.supplier_gstin == A)
    assert shree.unpaid_total == Decimal("150") and shree.unpaid_count == 2  # one group, so "pay all" covers both
    other = next(s for s in sums if s.supplier == "Other Co")
    assert other.supplier_gstin is None and other.unpaid_total == Decimal("7")


def test_name_used_by_two_gstins_is_not_guessed(store):
    store.add("1", _inv(number="A1"), {}, "")
    store.add("2", _inv(gstin="29AABCU9603R1ZJ", number="B1"), {}, "")
    i = store.add("3", _inv(gstin=None, number="X1"), {}, "")
    assert payables.supplier_keys(store.list())[i] == "name:shreetraders"


def test_corrected_date_moves_the_due_date_and_leaving_approved_clears_payment(store):
    i = store.add("a.png", _inv(d=date(2026, 7, 10)), {}, "")  # date misread; due 2026-08-09
    store.update(i, _inv(d=date(2026, 6, 10)))  # reviewer fixes the date
    assert store.get(i)["due_date"] == "2026-07-10"
    store.set_status(i, "approved")
    store.mark_paid(i, date(2026, 7, 1), "NEFT", "UTR1")
    store.update(i, _inv(d=date(2026, 6, 10)), status="pending")
    r = store.get(i)
    assert (r["payment_status"], r["paid_on"], r["payment_mode"], r["payment_ref"]) == ("unpaid", None, None, None)
