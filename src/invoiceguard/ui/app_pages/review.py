import streamlit as st

from invoiceguard.ui.common import empty_state, invoice_label, review_form, show_document, show_findings, store

view = st.segmented_control("Show", ["Waiting for review", "Rejected"], default="Waiting for review", required=True,
                            key="review_view")
rows = store().list("pending" if view == "Waiting for review" else "rejected")

if not rows:
    if view == "Waiting for review":
        empty_state("**All caught up.** No invoices are waiting for review.", link="app_pages/scan.py",
                    link_label="Scan an invoice", icon=":material/task_alt:")
    else:
        empty_state("No rejected invoices.", icon=":material/task_alt:")
    st.stop()


def _problems(r) -> int:
    return sum(i["severity"] == "error" for i in r["result"].get("issues", []))


# Oldest first, so nothing waits forever; invoices with problems are marked.
rows = sorted(rows, key=lambda r: r["id"])
by_id = {r["id"]: r for r in rows}
chosen = st.selectbox(f"{len(rows)} invoice(s). Pick one to check", list(by_id), key="review_pick",
                      format_func=lambda i: invoice_label(by_id[i]) + (f" · {_problems(by_id[i])} problem(s)" if _problems(by_id[i]) else ""))
row = by_id[chosen]

left, right = st.columns([1, 1.2])
with left:
    show_document(row["id"])
with right:
    show_findings(row)
    if row["status"] == "rejected":
        if st.button("Move back to review", icon=":material/undo:"):
            store().set_status(row["id"], "pending")
            st.rerun()
    else:
        review_form(row)
