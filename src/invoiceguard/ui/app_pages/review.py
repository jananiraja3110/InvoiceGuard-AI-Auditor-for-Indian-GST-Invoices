import streamlit as st

from invoiceguard.ui.common import empty_state, invoice_label, store
from invoiceguard.ui.workspace import verdict, workspace

with st.container(horizontal=True, vertical_alignment="center", key="igpick"):
    view = st.segmented_control("Show", ["Waiting for review", "Rejected"], default="Waiting for review", required=True,
                                key="review_view", label_visibility="collapsed", size="large")
    rows = store().list("pending" if view == "Waiting for review" else "rejected")
    # Oldest first, so nothing waits forever. The label says where each invoice stands.
    by_id = {r["id"]: r for r in sorted(rows, key=lambda r: r["id"])}
    chosen = None
    if by_id:
        chosen = st.selectbox("Invoice to check", list(by_id), key="review_pick", label_visibility="collapsed",
                              format_func=lambda i: f"{invoice_label(by_id[i])} · {verdict(by_id[i])[1]}")
    if chosen is not None and view == "Rejected" and st.button("Move back to review", icon=":material/undo:"):
        store().set_status(chosen, "pending")
        st.rerun()

if chosen is None:
    if view == "Waiting for review":
        empty_state("**All caught up.** No invoices are waiting for review.", link="app_pages/scan.py",
                    link_label="Scan an invoice", icon=":material/task_alt:")
    else:
        empty_state("No rejected invoices.", icon=":material/task_alt:")
    st.stop()

workspace(by_id[chosen], editable=view == "Waiting for review")
