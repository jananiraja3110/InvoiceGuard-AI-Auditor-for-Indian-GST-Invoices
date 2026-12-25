"""Streamlit review UI. Run with: streamlit run src/invoiceguard/ui/app.py"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from invoiceguard.extraction.normalize import normalize_gstin, parse_amount, parse_date
from invoiceguard.pipeline import AuditPipeline
from invoiceguard.schemas import Invoice, LineItem, Severity

st.set_page_config(page_title="InvoiceGuard", layout="wide")

FIELD_LABELS = {
    "vendor_name": "Vendor name", "vendor_gstin": "Vendor GSTIN", "buyer_gstin": "Buyer GSTIN",
    "invoice_number": "Invoice number", "invoice_date": "Invoice date (YYYY-MM-DD)", "taxable_value": "Taxable value",
    "cgst": "CGST", "sgst": "SGST", "igst": "IGST", "grand_total": "Grand total",
}


@st.cache_resource(show_spinner="Loading model...")
def get_pipeline() -> AuditPipeline:
    return AuditPipeline(model_dir=os.getenv("MODEL_DIR", "models/layoutlmv3-invoice"),
                         db_path=os.getenv("DATABASE_PATH", "invoiceguard.db"))


def first_page_image(data: bytes, suffix: str) -> Image.Image:
    if suffix == ".pdf":
        import fitz

        with fitz.open(stream=data, filetype="pdf") as doc:
            pix = doc[0].get_pixmap(matrix=fitz.Matrix(150 / 72, 150 / 72))
            return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    import io

    return Image.open(io.BytesIO(data)).convert("RGB")


def process(upload) -> dict:
    data = upload.getvalue()
    key = hashlib.sha256(data).hexdigest()[:16]
    cache = st.session_state.setdefault("results", {})
    if key not in cache:
        suffix = Path(upload.name).suffix.lower()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / f"upload{suffix}"
            path.write_bytes(data)
            result = get_pipeline().process_file(path, file_name=upload.name)
        cache[key] = {"result": result.to_dict(), "image": first_page_image(data, suffix)}
    return cache[key]


def show_findings(res: dict) -> None:
    if res["needs_review"]:
        st.warning(f"Needs review: {len(res['review_fields'])} field(s) to check")
    else:
        st.success("All checks passed")
    for i in res["issues"]:
        (st.error if i["severity"] == Severity.ERROR.value else st.warning)(f"**{i['code']}** - {i['message']}")
    qr = {"decoded": "E-invoice QR decoded and cross-checked (signature not verified)",
          "unreadable": "QR found but its payload is not an e-invoice", "absent": "No e-invoice QR found"}[res["qr_status"]]
    st.caption(f"{qr} · extractor: {res['extractor']} · OCR {res['timings'].get('ocr_s', 0):.1f}s, "
               f"extraction {res['timings'].get('extract_s', 0):.2f}s")


def review_form(res: dict) -> None:
    inv = res["invoice"]
    conf = inv.get("confidence", {})
    flagged = set(res["review_fields"])
    values = {}
    with st.form(f"form_{res['invoice_id']}"):
        cols = st.columns(2)
        for n, (field, label) in enumerate(FIELD_LABELS.items()):
            mark = " (check)" if field in flagged else ""
            help_ = f"model confidence {conf[field]:.2f}" if field in conf else "not found by the extractor"
            values[field] = cols[n % 2].text_input(label + mark, value="" if inv[field] is None else str(inv[field]),
                                                   help=help_, key=f"{res['invoice_id']}_{field}")
        st.markdown("**Line items**")
        items = pd.DataFrame(inv["line_items"] or [], columns=["description", "hsn_sac", "quantity", "unit_price", "amount"]).astype("string")
        edited = st.data_editor(items, num_rows="dynamic", width="stretch", key=f"{res['invoice_id']}_items")
        c1, c2, c3 = st.columns(3)
        approve = c1.form_submit_button("Save and approve", type="primary")
        save = c2.form_submit_button("Save corrections")
        reject = c3.form_submit_button("Reject")
    if approve or save or reject:
        new = Invoice(
            vendor_name=values["vendor_name"] or None,
            vendor_gstin=normalize_gstin(values["vendor_gstin"])[0], buyer_gstin=normalize_gstin(values["buyer_gstin"])[0],
            invoice_number=values["invoice_number"] or None, invoice_date=parse_date(values["invoice_date"]),
            taxable_value=parse_amount(values["taxable_value"]), cgst=parse_amount(values["cgst"]),
            sgst=parse_amount(values["sgst"]), igst=parse_amount(values["igst"]), grand_total=parse_amount(values["grand_total"]),
            line_items=[LineItem(description=r.get("description") or None, hsn_sac=r.get("hsn_sac") or None,
                                 quantity=parse_amount(r.get("quantity")), unit_price=parse_amount(r.get("unit_price")),
                                 amount=parse_amount(r.get("amount")))
                        for r in edited.fillna("").to_dict("records") if any(r.values())],
            confidence=conf,
        )
        status = "approved" if approve else ("rejected" if reject else None)
        updated = get_pipeline().save_corrections(res["invoice_id"], new, status)
        res.update(updated)
        st.toast(f"Invoice #{res['invoice_id']} saved" + (f" and {status}" if status else ""))
        st.rerun()


def upload_tab() -> None:
    uploads = st.file_uploader("Upload invoices (PDF or photo)", type=["pdf", "png", "jpg", "jpeg", "webp"],
                               accept_multiple_files=True)
    for up in uploads or []:
        with st.spinner(f"Reading {up.name}..."):
            item = process(up)
        res = item["result"]
        st.subheader(f"{up.name}  ·  #{res['invoice_id']}")
        left, right = st.columns([1, 1.2])
        left.image(item["image"], width="stretch")
        with right:
            show_findings(res)
            review_form(res)
        st.divider()


def list_tab() -> None:
    store = get_pipeline().store
    rows = store.list()
    if not rows:
        st.info("No invoices yet. Upload some in the first tab.")
        return
    df = pd.DataFrame([{"id": r["id"], "file": r["file_name"], "status": r["status"], "vendor": r["vendor_name"],
                        "invoice_no": r["invoice_number"], "date": r["invoice_date"], "total": r["grand_total"],
                        "errors": sum(i["severity"] == "error" for i in r["result"]["issues"]),
                        "warnings": sum(i["severity"] == "warning" for i in r["result"]["issues"])} for r in rows])
    st.dataframe(df, width="stretch", hide_index=True)
    c1, c2 = st.columns(2)
    c1.download_button("Download approved (CSV)", store.export_csv(), "approved_invoices.csv", "text/csv")
    c2.download_button("Download approved (Excel)", store.export_excel(), "approved_invoices.xlsx")


st.title("InvoiceGuard")
st.caption("AI invoice auditor for Indian GST invoices: extract, validate, catch duplicates and unusual prices, then review and export.")
with st.sidebar:
    p = get_pipeline()
    st.markdown(f"**Extractor:** {p.extractor_name}")
    st.markdown("**Review:** a field is flagged when its confidence is below its threshold (chosen on validation "
                "data), when it is missing, or when a check fails. Values confirmed by the e-invoice QR are accepted.")
    with st.expander("Confidence thresholds"):
        st.table(pd.DataFrame({"threshold": {**p.thresholds.per_field, "other fields": p.thresholds.default}}))
    st.caption("An audit and data-entry assistant. It does not file GST returns or give tax advice.")
tab1, tab2 = st.tabs(["Upload and review", "All invoices"])
with tab1:
    upload_tab()
with tab2:
    list_tab()
