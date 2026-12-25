"""Shared helpers for the Streamlit pages: the cached pipeline, money formatting, findings, the review form and
the payment dialogs."""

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

from invoiceguard.extraction.normalize import normalize_gstin, parse_amount, parse_date
from invoiceguard.pipeline import AuditPipeline
from invoiceguard.review import Thresholds
from invoiceguard.schemas import Invoice, LineItem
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


@st.cache_resource(show_spinner="Loading the AI model (only the first time, about 10 seconds)...")
def _pipeline(model: str, db: str) -> AuditPipeline:
    return AuditPipeline(model_dir=model, db_path=db)


def get_pipeline() -> AuditPipeline:
    """The full pipeline with the AI model. Loaded on first use (scanning or saving), not on every page."""
    return _pipeline(str(model_dir()), db_path())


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


def money_col(label: str):
    """A sortable money column: amounts with thousands separators and 2 decimals; the ₹ goes in the header."""
    return st.column_config.NumberColumn(f"{label} (₹)", format="accounting")


def date_col(label: str):
    return st.column_config.DateColumn(label, format="DD/MM/YYYY")


def status_badge(status: str) -> None:
    label, color, icon = STATUS_BADGE[status]
    st.badge(label, color=color, icon=icon)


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


def show_document(invoice_id: int) -> None:
    doc = store().get_document(invoice_id)
    if doc is None:
        st.info("The original file was not kept for this invoice (it was added before files were stored).",
                icon=":material/image_not_supported:")
        return
    name, data = doc
    pages = min(page_count(data, name), 10)  # the pipeline reads at most 10 pages
    page = 1
    if pages > 1:
        page = st.segmented_control(f"Page ({pages} pages; totals are usually on the last one)", list(range(1, pages + 1)),
                                    default=1, required=True, key=f"page_{invoice_id}")
    img = page_image(data, name, page - 1)
    if img is not None:
        st.image(img, width="stretch", alt=f"Page {page} of the uploaded invoice {name}")
    else:
        st.warning("This file cannot be shown as a picture.", icon=":material/broken_image:")
    st.download_button("Download original file", data, file_name=Path(name).name, icon=":material/download:",
                       key=f"dl_doc_{invoice_id}")


def show_findings(row: dict) -> None:
    res = row["result"]
    issues = res.get("issues", [])
    errors = [i for i in issues if i["severity"] == "error"]
    if row["status"] == "approved":
        st.success("Approved. This invoice counts in payments and GST totals.", icon=":material/check_circle:")
    elif row["status"] == "rejected":
        st.error("Rejected. It is not counted anywhere.", icon=":material/cancel:")
    elif errors:
        st.error(f"{len(errors)} problem(s) found. Check before approving.", icon=":material/error:")
    elif res.get("needs_review"):
        st.warning(f"Please check {len(res.get('review_fields', []))} field(s) marked below.", icon=":material/visibility:")
    else:
        st.success("All checks passed. You can approve it.", icon=":material/task_alt:")
    for i in issues:
        title = ISSUE_TITLES.get(i["code"], i["code"].replace("_", " ").capitalize())
        icon = ":material/error:" if i["severity"] == "error" else ":material/warning:"
        (st.error if i["severity"] == "error" else st.warning)(f"**{title}.** {i['message']}", icon=icon)
    qr = {"decoded": "E-invoice QR read and cross-checked (signature not verified)",
          "unreadable": "A QR code was found but it is not an e-invoice QR", "absent": "No e-invoice QR code"}
    t = res.get("timings", {})
    st.caption(f"{qr.get(res.get('qr_status'), '')} · read by {res.get('extractor', '?')} · "
               f"{res.get('page_count', 1)} page(s) · {t.get('total_s', 0):.1f} s")


def _text(v) -> str:
    return "" if v is None else str(v)


def review_form(row: dict) -> None:
    """Editable fields and line items. Saving re-runs every check on the corrected values."""
    inv_id, inv, res = row["id"], row["invoice"], row["result"]
    flagged = set(res.get("review_fields", []))
    conf = inv.confidence
    values = {}
    has_errors = any(i["severity"] == "error" for i in res.get("issues", []))
    note = st.session_state.pop(f"review_note_{inv_id}", None)
    if note:
        st.warning(note, icon=":material/priority_high:")
    with st.form(f"review_{inv_id}", border=True):
        if flagged:
            st.caption(":orange[:material/visibility:] Fields marked **check** need a look.")
        cols = st.columns(2)
        for n, (field, label) in enumerate(FIELD_LABELS.items()):
            mark = " · check" if field in flagged else ""
            help_ = (f"AI confidence {conf[field]:.0%}" if field in conf else "Not found on the invoice")
            if field == "invoice_date":
                help_ += ". Day first, for example 10/07/2026 for 10 July 2026."
            v = getattr(inv, field)
            shown = v.strftime("%d/%m/%Y") if field == "invoice_date" and v else _text(v)
            values[field] = cols[n % 2].text_input(label + mark, value=shown, help=help_, key=f"f_{inv_id}_{field}")
        st.markdown("**Line items**")
        items = pd.DataFrame([it.model_dump() for it in inv.line_items],
                             columns=["description", "hsn_sac", "quantity", "unit_price", "amount"]).astype("string")
        edited = st.data_editor(items, num_rows="dynamic", width="stretch", key=f"items_{inv_id}", hide_index=True,
                                column_config={"description": "Description", "hsn_sac": "HSN/SAC", "quantity": "Qty",
                                               "unit_price": "Rate", "amount": "Amount"})
        override = False
        if has_errors:
            override = st.checkbox("Approve anyway: I have checked the problems listed above", key=f"override_{inv_id}",
                                   help="Only approved invoices can be paid. Tick this only if the problem is not real.")
        with st.container(horizontal=True):
            approve = st.form_submit_button("Save and approve", type="primary", icon=":material/check:")
            save = st.form_submit_button("Save corrections", icon=":material/save:")
            reject = st.form_submit_button("Reject", icon=":material/close:")
    if not (approve or save or reject):
        return
    rows = edited.fillna("").to_dict("records")
    unreadable = [FIELD_LABELS[f] for f in AMOUNT_FIELDS if values[f].strip() and parse_amount(values[f]) is None]
    if values["invoice_date"].strip() and parse_date(values["invoice_date"]) is None:
        unreadable.append("Invoice date")
    if any(str(r.get(c) or "").strip() and parse_amount(r.get(c)) is None
           for r in rows for c in ("quantity", "unit_price", "amount")):
        unreadable.append("a number in the line items")
    if unreadable:
        st.error("Not saved. These values could not be understood: " + ", ".join(unreadable)
                 + ". Use numbers like 1,18,000.50 and dates like 10/07/2026.", icon=":material/error:")
        return
    new = Invoice(
        vendor_name=values["vendor_name"].strip() or None,
        vendor_gstin=normalize_gstin(values["vendor_gstin"])[0], buyer_gstin=normalize_gstin(values["buyer_gstin"])[0],
        invoice_number=values["invoice_number"].strip() or None, invoice_date=parse_date(values["invoice_date"]),
        taxable_value=parse_amount(values["taxable_value"]), cgst=parse_amount(values["cgst"]),
        sgst=parse_amount(values["sgst"]), igst=parse_amount(values["igst"]), grand_total=parse_amount(values["grand_total"]),
        line_items=[LineItem(description=r.get("description") or None, hsn_sac=r.get("hsn_sac") or None,
                             quantity=parse_amount(r.get("quantity")), unit_price=parse_amount(r.get("unit_price")),
                             amount=parse_amount(r.get("amount")))
                    for r in rows if any(r.values())],
        confidence=conf,
    )
    if approve and new.grand_total is None:
        st.error("Not approved. Enter the grand total first: it is the amount to pay.", icon=":material/error:")
        return
    if reject:
        get_pipeline().save_corrections(inv_id, new, "rejected")
        st.toast(f"Invoice #{inv_id} rejected", icon=":material/close:")
        st.rerun()
    # Save first: every check runs again on the corrected values. Approve only if no problem is left,
    # or if the reviewer has ticked "Approve anyway".
    result = get_pipeline().save_corrections(inv_id, new)
    if approve:
        errors = [i for i in result["issues"] if i["severity"] == "error"]
        if errors and not override:
            st.session_state[f"review_note_{inv_id}"] = (
                f"Saved but not approved: {len(errors)} problem(s) remain (listed above). Fix them, or tick "
                "\"Approve anyway\" if you have checked that they are not real.")
            st.rerun()
        store().set_status(inv_id, "approved")
        st.toast(f"Invoice #{inv_id} approved", icon=":material/check:")
    else:
        st.toast(f"Invoice #{inv_id} saved", icon=":material/save:")
    st.rerun()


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
    st.metric("Amount", inr(inv.grand_total))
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
    st.markdown(f"Record **one payment** for all **{len(invoice_ids)}** unpaid invoice(s) of **{supplier}**.")
    st.metric("Total to pay", inr(total))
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
    with st.container(border=True, horizontal_alignment="center"):
        st.markdown(f"### {icon}")
        st.markdown(message)
        if link:
            st.page_link(link, label=link_label, icon=":material/arrow_forward:")
