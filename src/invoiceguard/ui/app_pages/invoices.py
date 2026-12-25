from datetime import date

import pandas as pd
import streamlit as st

from invoiceguard.ui.common import (STATUS_BADGE, date_col, delete_dialog, empty_state, invoice_label, money_col, show_document,
                                    show_findings, store)

rows = store().list()
if not rows:
    empty_state("No invoices yet.", link="app_pages/scan.py", link_label="Scan an invoice", icon=":material/receipt_long:")
    st.stop()

with st.container(horizontal=True, vertical_alignment="bottom"):
    q = st.text_input("Search", placeholder="Supplier, GSTIN, invoice number or file name", key="inv_search",
                      icon=":material/search:")
    status = st.segmented_control("Status", ["Waiting for review", "Approved", "Rejected"], selection_mode="multi",
                                  key="inv_status")
    pay = st.segmented_control("Payment", ["Unpaid", "Paid"], selection_mode="multi", key="inv_pay",
                               help="Only approved invoices can be paid.")

STATUS = {"Waiting for review": "pending", "Approved": "approved", "Rejected": "rejected"}
want_status = {STATUS[s] for s in status} if status else None
want_pay = {p.lower() for p in pay} if pay else None
needle = q.strip().lower()


def _match(r) -> bool:
    inv = r["invoice"]
    if want_status and r["status"] not in want_status:
        return False
    if want_pay and (r["status"] != "approved" or r["payment_status"] not in want_pay):
        return False
    hay = " ".join(str(x or "") for x in (inv.vendor_name, inv.vendor_gstin, inv.invoice_number, r["file_name"])).lower()
    return needle in hay


shown = [r for r in rows if _match(r)]
df = pd.DataFrame([{"id": r["id"], "file": r["file_name"], "status": STATUS_BADGE[r["status"]][0], "vendor": r["invoice"].vendor_name,
                    "invoice_no": r["invoice"].invoice_number, "date": r["invoice"].invoice_date,
                    "total": float(r["invoice"].grand_total) if r["invoice"].grand_total is not None else None,
                    "payment": r["payment_status"].capitalize() if r["status"] == "approved" else "-",
                    "due": date.fromisoformat(r["due_date"]) if r["due_date"] else None,
                    "errors": sum(i["severity"] == "error" for i in r["result"].get("issues", [])),
                    "warnings": sum(i["severity"] == "warning" for i in r["result"].get("issues", []))} for r in shown],
                  columns=["id", "file", "status", "vendor", "invoice_no", "date", "total", "payment", "due", "errors", "warnings"])
st.caption(f"{len(shown)} of {len(rows)} invoice(s)")
st.dataframe(df, hide_index=True, width="stretch", alt="Stored invoices matching the search and filters.", placeholder="-",
             column_config={"id": "#", "file": "File", "status": "Status", "vendor": "Supplier", "invoice_no": "Invoice no.",
                            "date": date_col("Date"), "total": money_col("Total"), "payment": "Payment",
                            "due": date_col("Due"), "errors": "Problems", "warnings": "Warnings"})

with st.container(horizontal=True):
    st.download_button("Export approved (Excel)", store().export_excel(), "approved_invoices.xlsx", icon=":material/table_view:",
                       help="Approved invoices, one row per line item, ready for Tally or your accountant.")
    st.download_button("Export approved (CSV)", store().export_csv(), "approved_invoices.csv", "text/csv",
                       icon=":material/download:")

if shown:
    by_id = {r["id"]: r for r in shown}
    with st.expander("Open an invoice", icon=":material/open_in_new:"):
        pick = st.selectbox("Invoice", list(by_id), format_func=lambda i: invoice_label(by_id[i]), key="inv_pick")
        row = by_id[pick]
        left, right = st.columns([1, 1.2])
        with left:
            show_document(pick)
        with right:
            show_findings(row)
            with st.container(horizontal=True):
                if row["status"] == "pending":
                    st.page_link("app_pages/review.py", label="Review it", icon=":material/fact_check:")
                elif st.button("Move back to review", icon=":material/undo:", key=f"unapprove_{pick}",
                               help="Use this if it was approved or rejected by mistake. "
                                    "Any payment recorded for it is cleared."):
                    store().set_status(pick, "pending")
                    st.toast(f"Invoice #{pick} is waiting for review again", icon=":material/undo:")
                    st.rerun()
                if st.button("Delete invoice", icon=":material/delete:", key=f"del_{pick}"):
                    delete_dialog(pick)
