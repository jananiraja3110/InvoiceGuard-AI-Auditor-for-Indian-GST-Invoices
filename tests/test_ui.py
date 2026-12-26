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


def test_refused_approval_does_not_confirm_the_values(env):
    """Nothing typed and a problem left: the values stay the AI's, with their scores, and the new check result is shown."""
    s = Store(env / "ui.db")
    wrong = _inv().model_copy(update={"grand_total": Decimal("999"), "confidence": {"vendor_name": 0.91, "grand_total": 0.97}})
    i = s.add("a.png", wrong, {"issues": [], "checked_by_person": False}, "")
    at = _app("review")
    _click(at, "Save and approve")
    row = s.get(i)
    assert row["status"] == "pending" and row["invoice"].confidence == wrong.confidence
    assert row["result"]["checked_by_person"] is False and [e["kind"] for e in s.events(i)] == ["checked"]
    assert any(w.value.startswith("Not approved: 1 problem left") for w in at.warning)
    assert "Total does not add up" in _shown(at) and "Checked by a person" not in _shown(at)
    at.checkbox(key=f"override_{i}").check()
    _click(at, "Save and approve")  # the reviewer has looked at the problem: now a person stands behind the values
    assert s.get(i)["status"] == "approved" and s.get(i)["result"]["checked_by_person"] is True
    assert [e["kind"] for e in s.events(i)] == ["checked", "approved"]


def test_saving_without_a_change_is_logged_as_confirmed(env):
    s = Store(env / "ui.db")
    scored = _inv().model_copy(update={"confidence": {"vendor_name": 0.91, "grand_total": 0.97}})
    i = s.add("a.png", scored, {"issues": [], "checked_by_person": False}, "")
    at = _app("review")
    _click(at, "Save corrections")
    assert "Checked by a person" in _shown(at) and "Values confirmed" in _shown(at)
    _click(at, "Save corrections")
    assert [e["kind"] for e in s.events(i)] == ["checked", "confirmed"]  # written down once


def test_unreadable_amount_is_not_saved(env):
    s = Store(env / "ui.db")
    i = s.add("a.png", _inv(), {"issues": []}, "")
    at = _app("review")
    at.text_input(key=f"f_{i}_grand_total").set_value("one hundred")  # words, not a number
    _click(at, "Save and approve")
    assert any("could not be understood" in e.value for e in at.error)
    row = s.get(i)
    assert row["status"] == "pending" and row["invoice"].grand_total == Decimal("118.00")


def test_rejecting_keeps_the_ai_scores_and_typed_corrections(env):
    s = Store(env / "ui.db")
    scored = _inv().model_copy(update={"confidence": {"vendor_name": 0.91, "grand_total": 0.97}})
    a, b = s.add("a.png", scored, {"issues": []}, ""), s.add("b.png", scored, {"issues": []}, "")
    at = _app("review")
    _click(at, "Reject")  # nothing typed: nobody confirmed the values, so they stay the AI's
    assert s.get(a)["status"] == "rejected" and s.get(a)["invoice"].confidence == scored.confidence
    assert [e["kind"] for e in s.events(a)] == ["checked", "rejected"]
    at.text_input(key=f"f_{b}_vendor_name").set_value("Another Name")
    _click(at, "Reject")
    assert s.get(b)["status"] == "rejected" and s.get(b)["invoice"].vendor_name == "Another Name"
    assert [e["kind"] for e in s.events(b)] == ["checked", "corrected", "rejected"]


def test_review_note_is_stored_once(env):
    s = Store(env / "ui.db")
    i = s.add("a.png", _inv(), {"issues": []}, "")
    at = _app("review")
    at.text_input(key=f"note_{i}").set_value("Called the supplier")
    _click(at, "Save corrections")
    assert at.text_input(key=f"note_{i}").value == ""
    _click(at, "Save corrections")
    assert [e["detail"] for e in s.events(i) if e["kind"] == "note"] == [{"text": "Called the supplier"}]


def _shown(at) -> str:
    return " ".join(h.value for h in at.html)


def test_nothing_read_then_typed_by_hand(env):
    """The AI found no values on the page: say so, and once a person has typed them, call them checked."""
    s = Store(env / "ui.db")
    i = s.add("photo.jpg", Invoice(), {"issues": [], "extractor": "layoutlmv3", "needs_review": True}, "")
    at = _app("review")
    assert "The AI found no values here" in _shown(at) and "0 of 10 fields" in _shown(at)
    for field, value in {"vendor_name": "Shree Traders", "taxable_value": "100", "igst": "18", "grand_total": "118"}.items():
        at.text_input(key=f"f_{i}_{field}").set_value(value)
    _click(at, "Save corrections")
    assert "Checked by a person" in _shown(at) and "No score" not in _shown(at)
    assert s.get(i)["result"]["checked_by_person"] is True and s.get(i)["invoice"].vendor_name == "Shree Traders"


def test_perfect_ai_scores_are_not_called_checked_by_a_person(env):
    s = Store(env / "ui.db")
    sure = _inv().model_copy(update={"confidence": {"vendor_name": 1.0, "grand_total": 1.0}})
    s.add("new.pdf", sure, {"issues": [], "checked_by_person": False}, "")
    assert "Checked by a person" not in _shown(_app("review")) and "100.0%" in _shown(_app("review"))
    s.delete(1)
    s.add("old.pdf", sure, {"issues": []}, "")  # an older version marked saved values only this way
    assert "Checked by a person" in _shown(_app("review"))


def test_camera_photo_opens_the_review_screen(env, monkeypatch):
    import io

    from PIL import Image

    from invoiceguard.ui import common

    i = Store(env / "ui.db").add("camera.jpg", _inv(), {"issues": []}, "")
    seen = []
    monkeypatch.setattr(common, "process_upload", lambda name, data: seen.append(name) or {"invoice_id": i, "error": None})

    def photo(height):
        buf = io.BytesIO()
        Image.new("RGB", (height * 16 // 9, height), "white").save(buf, "JPEG")
        return buf.getvalue()

    at = _app("scan")
    at.segmented_control(key="scan_mode").set_value("Take photo").run()
    assert not at.exception and not seen
    at.camera_input[0].upload("photo.jpg", photo(480), "image/jpeg").run()
    assert not at.exception, at.exception
    assert any("only 480 pixels high" in w.value for w in at.warning)  # small text may be misread
    assert at.text_input(key=f"f_{i}_vendor_name").value == "Shree Traders"
    at.camera_input[0].upload("photo.jpg", photo(1080), "image/jpeg").run()
    assert not at.exception and not any("pixels high" in w.value for w in at.warning)
    assert all(n.startswith("camera_") and n.endswith(".jpg") for n in seen)


def test_text_from_a_scan_is_never_used_as_html(env):
    """Supplier names, file names and messages come from the scanned page. They must show up as text."""
    evil = "<script>alert(1)</script><img src=x onerror=alert(2)>"
    inv = _inv().model_copy(update={"vendor_name": evil, "invoice_number": evil, "confidence": {"vendor_name": 0.9}})
    s = Store(env / "ui.db")
    i = s.add(f"{evil}.png", inv, {"issues": [{"code": evil, "message": evil, "severity": "error", "field": "vendor_name"}],
                                   "extractor": evil}, "")
    s.add_note(i, evil)
    for page in ("dashboard", "review", "invoices", "scan"):
        for h in _app(page).html:
            assert "<script" not in h.value and "<img" not in h.value, page


def test_several_files_show_one_line_each_and_open_in_review(env, monkeypatch):
    from invoiceguard.ui import common

    s = Store(env / "ui.db")
    ids = iter([s.add("a.png", _inv(), {"issues": []}, ""), s.add("b.png", _inv("ST/002"), {"issues": []}, "")])
    done = {}
    monkeypatch.setattr(common, "process_upload",  # reading files is tested elsewhere; this is about the screen
                        lambda name, data: done.setdefault(name, {"invoice_id": next(ids, None), "error": None}))
    at = _app("scan")
    at.file_uploader(key="scan_files").upload("a.png", b"1", "image/png").upload("b.png", b"2", "image/png").run()
    assert not at.exception, at.exception
    second = done["b.png"]["invoice_id"]
    at.button(key=f"open_{second}").click().run()
    assert not at.exception and at.title[0].value == "Review queue"
    assert at.selectbox(key="review_pick").value == second


def test_sample_opens_the_full_review_screen(env, monkeypatch):
    from invoiceguard.ui import common

    i = Store(env / "ui.db").add("a.png", _inv(), {"issues": []}, "")
    seen = []
    monkeypatch.setattr(common, "process_upload", lambda name, data: seen.append((name, len(data))) or {"invoice_id": i, "error": None})
    at = _app("scan")
    at.segmented_control(key="scan_mode").set_value("Try a sample").run()
    _click(at, "Read this sample")
    assert seen[0][0] == "01_clean_invoice.png" and seen[0][1] > 1000
    assert at.text_input(key=f"f_{i}_vendor_name").value == "Shree Traders"


def test_tables_show_rupees_the_indian_way(env):
    import pandas as pd

    from invoiceguard.ui.common import inr, rupees

    df = pd.DataFrame({"Total": [1234567.5, None, -105252.54], "Name": ["a", None, "c"]})
    shown = rupees(df, "Total")
    html = shown.to_html()
    assert "12,34,567.50" in html and "-1,05,252.54" in html and "nan" not in html.lower() and "None" not in html
    assert shown.data["Total"].iloc[0] == 1234567.5  # still a number, so the column sorts correctly
    assert inr("999") == "₹999.00" and inr(None) == "-"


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
