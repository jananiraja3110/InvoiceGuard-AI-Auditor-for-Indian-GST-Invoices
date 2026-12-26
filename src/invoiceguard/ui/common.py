"""Shared helpers for the Streamlit pages: the cached pipeline, money and date formatting, uploads and the payment
dialogs. The review screen is in workspace.py, the colours and HTML pieces are in look.py."""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from invoiceguard.pipeline import AuditPipeline
from invoiceguard.review import Thresholds
from invoiceguard.storage import PAYMENT_MODES, Store

UPLOAD_TYPES = ["pdf", "png", "jpg", "jpeg", "webp"]
AMOUNT_FIELDS = ["taxable_value", "cgst", "sgst", "igst", "grand_total"]

FIELD_LABELS = {
    "vendor_name": "Supplier name", "vendor_gstin": "Supplier GSTIN", "buyer_gstin": "Buyer GSTIN",
    "invoice_number": "Invoice number", "invoice_date": "Invoice date", "taxable_value": "Taxable value",
    "cgst": "CGST", "sgst": "SGST", "igst": "IGST", "grand_total": "Grand total",
}

# Plain-language titles for the check results.
ISSUE_TITLES = {
    "TOTAL_MISMATCH": "Total does not add up",
    "TAXABLE_MISMATCH": "Line amounts do not add up to the taxable value",
    "LINE_MISMATCH": "Quantity x rate does not match the line amount",
    "INVALID_GSTIN": "GSTIN is not valid",
    "MISSING_FIELD": "Something is missing",
    "CGST_SGST_UNEQUAL": "CGST and SGST should be equal",
    "WRONG_GST_TYPE": "Wrong GST type for this supply",
    "GST_TYPE_CONFLICT": "Both IGST and CGST/SGST are charged",
    "QR_MISMATCH": "Printed value differs from the e-invoice QR",
    "DUPLICATE": "Already uploaded: this looks like a duplicate",
    "POSSIBLE_DUPLICATE": "Possible duplicate",
    "PRICE_ANOMALY": "Unusual price for this supplier",
    "OCR_REPAIRED": "A value was auto-corrected, please confirm",
    "PAGES_DISAGREE": "Pages of this file disagree",
    "NOT_ADDRESSED_TO_US": "This invoice is not addressed to your company",
}

STATUS_BADGE = {"pending": ("Waiting for review", "orange", ":material/hourglass_top:"),
                "approved": ("Approved", "green", ":material/check_circle:"),
                "rejected": ("Rejected", "red", ":material/cancel:")}


def model_dir() -> Path:
    return Path(os.getenv("MODEL_DIR", "models/layoutlmv3-invoice"))


def db_path() -> str:
    return os.getenv("DATABASE_PATH", "invoiceguard.db")


@st.cache_resource(show_spinner="Loading the AI model (only for the first invoice, 10 seconds to 2 minutes)...")
def _pipeline(model: str, db: str) -> AuditPipeline:
    return AuditPipeline(model_dir=model, db_path=db)


def get_pipeline() -> AuditPipeline:
    """The full pipeline with the AI model. Loaded when the first invoice is scanned, not on every page."""
    return _pipeline(str(model_dir()), db_path())


@st.cache_resource(show_spinner=False)
def _checker(model: str, db: str) -> AuditPipeline:
    return AuditPipeline(model_dir=model, db_path=db, use_model=False)


def get_checker() -> AuditPipeline:
    """The same checks and thresholds without the AI model: saving corrections does not have to wait for it."""
    return _checker(str(model_dir()), db_path())


@st.cache_resource(show_spinner=False)
def _store(db: str) -> Store:
    return Store(db)


def store() -> Store:
    """The database alone: pages that only show data open without loading the model."""
    return _store(db_path())


def model_available() -> bool:
    return (model_dir() / "config.json").exists()


def thresholds() -> Thresholds:
    return Thresholds.load(model_dir() / "review_threshold.json")


def person_checked(row: dict) -> bool:
    """True once a person has saved the values: they are a person's from then on, not the AI's."""
    known = row["result"].get("checked_by_person")
    if known is None:  # saved by an older version, which only set every score to exactly 1.0
        scores = row["invoice"].confidence.values()
        return bool(scores) and all(c == 1.0 for c in scores)
    return known


def ai_confidence(row: dict) -> float | None:
    """Average AI confidence over the main fields; None if the AI gave no scores or a person has checked the values."""
    conf = row["invoice"].confidence
    scores = [conf[f] for f in FIELD_LABELS if f in conf]
    return None if not scores or person_checked(row) else sum(scores) / len(scores)


def average_confidence(rows: list[dict]) -> float | None:
    scores = [c for r in rows if (c := ai_confidence(r)) is not None]
    return sum(scores) / len(scores) if scores else None


def inr(value) -> str:
    """Rupees with Indian digit grouping: 1234567.5 -> ₹12,34,567.50."""
    if value is None or value == "":
        return "-"
    v = Decimal(str(value)).quantize(Decimal("0.01"))
    sign, v = ("-" if v < 0 else ""), abs(v)
    whole, frac = f"{v:.2f}".split(".")
    head, tail = whole[:-3], whole[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return f"{sign}₹{','.join([*groups, tail])}.{frac}"


def fmt_date(v) -> str:
    if not v:
        return "-"
    d = date.fromisoformat(v) if isinstance(v, str) else v
    return d.strftime("%d %b %Y")


def amount(row: dict) -> float | None:
    """The invoice total as a number for a table (None if it was not read)."""
    total = row["invoice"].grand_total
    return None if total is None else float(total)


def rupees(df: pd.DataFrame, *columns: str):
    """The table with these columns in Indian digit grouping (1,05,252.54), which Streamlit has no format for. The cells
    stay numbers, so sorting works. Use it together with money_col()."""
    return df.style.format({c: lambda v: inr(v).replace("₹", "") for c in columns}, na_rep="-")


def money_col(label: str):
    """The header of a money column with the ₹ sign; rupees() formats the amounts."""
    return st.column_config.NumberColumn(f"{label} (₹)")


def date_col(label: str):
    return st.column_config.DateColumn(label, format="DD/MM/YYYY")


def status_column() -> st.column_config.MultiselectColumn:
    """Invoice status as a coloured label. Cells hold a list with one of the names in STATUS_BADGE."""
    return st.column_config.MultiselectColumn("Status", options=[b[0] for b in STATUS_BADGE.values()],
                                              color=["#7A5010", "#0B6B5C", "#8C2F2D"])


def _is_pdf(name: str) -> bool:
    return name.lower().endswith(".pdf")


def page_count(data: bytes, name: str) -> int:
    if not _is_pdf(name):
        return 1
    try:
        import fitz

        with fitz.open(stream=data, filetype="pdf") as doc:
            return len(doc)
    except Exception:
        return 1


def page_image(data: bytes, name: str, page: int = 0) -> Image.Image | None:
    """One page of the uploaded file as an image (page counts from 0)."""
    try:
        if _is_pdf(name):
            import fitz

            with fitz.open(stream=data, filetype="pdf") as doc:
                pix = doc[page].get_pixmap(matrix=fitz.Matrix(150 / 72, 150 / 72))
                return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:  # damaged or unsupported file: the page shows a message instead
        return None


def process_upload(name: str, data: bytes) -> dict:
    """Run the audit once per distinct file in this session and return the stored result."""
    key = hashlib.sha256(data).hexdigest()[:16]
    done = st.session_state.setdefault("processed", {})
    if key in done and done[key]["invoice_id"] is not None and store().get(done[key]["invoice_id"]) is None:
        del done[key]  # it was deleted: uploading the same file again reads it again
    if key not in done:
        suffix = Path(name).suffix.lower() or ".jpg"
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / f"upload{suffix}"
            path.write_bytes(data)
            try:
                result = get_pipeline().process_file(path, file_name=name)
                done[key] = {"invoice_id": result.invoice_id, "error": None}
            except Exception as e:  # unreadable file, corrupt PDF, ...
                done[key] = {"invoice_id": None, "error": str(e)}
    return done[key]


def camera_file_name() -> str:
    return f"camera_{datetime.now():%Y%m%d_%H%M%S}.jpg"


def _due_and_payment_fields(prefix: str, default_due: date | None, show_due: bool):
    due = st.date_input("Due date", value=default_due, key=f"{prefix}_due", format="DD/MM/YYYY") if show_due else None
    paid_on = st.date_input("Paid on", value="today", key=f"{prefix}_on", format="DD/MM/YYYY", max_value=date.today())
    mode = st.selectbox("Payment mode", PAYMENT_MODES, key=f"{prefix}_mode")
    ref = st.text_input("Reference (UTR, cheque no.)", key=f"{prefix}_ref", max_chars=60,
                        help="Optional. The bank reference makes it easy to match with your bank statement.")
    return due, paid_on, mode, ref


@st.dialog("Record payment", icon=":material/payments:")
def pay_dialog(invoice_id: int) -> None:
    row = store().get(invoice_id)
    inv = row["invoice"]
    st.markdown(f"**{inv.vendor_name or 'Unknown supplier'}** · invoice {inv.invoice_number or '-'}")
    st.metric("Amount", inr(inv.grand_total), border=True)
    due0 = date.fromisoformat(row["due_date"]) if row["due_date"] else None
    due, paid_on, mode, ref = _due_and_payment_fields(f"pay_{invoice_id}", due0, show_due=True)
    with st.container(horizontal=True):
        if st.button("Mark as paid", type="primary", icon=":material/check:"):
            store().set_due_date(invoice_id, due)
            store().mark_paid(invoice_id, paid_on, mode, ref.strip())
            st.toast(f"Payment of {inr(inv.grand_total)} recorded", icon=":material/check:")
            st.rerun()
        if st.button("Only save due date", icon=":material/event:"):
            store().set_due_date(invoice_id, due)
            st.toast("Due date saved", icon=":material/event:")
            st.rerun()


@st.dialog("Pay supplier", icon=":material/payments:", width="medium")
def pay_all_dialog(supplier: str, invoice_ids: list[int], total) -> None:
    st.markdown(f"**{supplier}** · one payment for {len(invoice_ids)} unpaid invoice(s)")
    st.metric("Total to pay", inr(total), border=True)
    _, paid_on, mode, ref = _due_and_payment_fields(f"payall_{supplier}", None, show_due=False)
    if st.button(f"Mark {len(invoice_ids)} invoice(s) as paid", type="primary", icon=":material/check:"):
        for i in invoice_ids:
            store().mark_paid(i, paid_on, mode, ref.strip())
        st.toast(f"Payment of {inr(total)} to {supplier} recorded", icon=":material/check:")
        st.rerun()


@st.dialog("Delete invoice", icon=":material/delete:")
def delete_dialog(invoice_id: int) -> None:
    row = store().get(invoice_id)
    inv = row["invoice"]
    st.warning(f"Delete invoice #{invoice_id} ({inv.vendor_name or 'unknown supplier'}, {inv.invoice_number or 'no number'}, "
               f"{inr(inv.grand_total)}) and its file? This cannot be undone.", icon=":material/warning:")
    with st.container(horizontal=True):
        if st.button("Delete", type="primary", icon=":material/delete:"):
            store().delete(invoice_id)
            st.toast(f"Invoice #{invoice_id} deleted", icon=":material/delete:")
            st.rerun()
        if st.button("Cancel"):
            st.rerun()


def invoice_label(row: dict) -> str:
    inv = row["invoice"]
    return (f"#{row['id']} · {inv.vendor_name or 'Unknown supplier'} · {inv.invoice_number or 'no number'} · "
            f"{inr(inv.grand_total)}")


def empty_state(message: str, *, link: str | None = None, link_label: str = "", icon: str = ":material/inbox:") -> None:
    with st.container(key="igcard-empty", horizontal_alignment="center"):
        st.markdown(f"## {icon}", text_alignment="center")
        st.markdown(message, text_alignment="center")
        if link:
            st.page_link(link, label=link_label, icon=":material/arrow_forward:")
