from datetime import datetime

import pandas as pd
import streamlit as st

from invoiceguard import payables
from invoiceguard.ui.common import empty_state, inr, money_col, rupees, store

rows = store().list()
months = payables.gst_summary(rows)
st.caption("Input tax on **approved** invoices by invoice month. Match these totals with your GSTR-2B before "
           "claiming input tax credit in GSTR-3B.")
if not months:
    empty_state("No approved invoices yet.", link="app_pages/review.py", link_label="Open the review queue",
                icon=":material/account_balance:")
    st.stop()

def _month(m: str) -> str:
    return datetime.strptime(m, "%Y-%m").strftime("%b %Y") if m != "No date" else m


df = pd.DataFrame([{"Month": _month(m["month"]), "Invoices": m["invoices"], "Taxable value": float(m["taxable_value"]),
                    "CGST": float(m["cgst"]), "SGST": float(m["sgst"]), "IGST": float(m["igst"]),
                    "Total tax": float(m["total_tax"]), "Invoice value": float(m["grand_total"])} for m in months])
total_tax = sum(m["total_tax"] for m in months)
with st.grid(3, min_column_width=165):
    st.metric("Total input tax", inr(total_tax), border=True, icon=":material/account_balance:", height="stretch")
    st.metric("Taxable value", inr(sum(m["taxable_value"] for m in months)), border=True, icon=":material/receipt:", height="stretch")
    st.metric("Approved invoices", sum(m["invoices"] for m in months), border=True, icon=":material/receipt_long:", height="stretch")

with st.card("Input tax by month", icon=":material/bar_chart:"):
    st.echarts_chart({
        "dataset": {"source": df},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {"top": 0},
        "grid": {"left": 8, "right": 16, "bottom": 8, "top": 32, "containLabel": True},
        "xAxis": {"type": "category"}, "yAxis": {"type": "value", "name": "₹"},
        "series": [{"type": "bar", "stack": "t", "name": n, "barMaxWidth": 24, "encode": {"x": "Month", "y": n}}
                   for n in ("CGST", "SGST", "IGST")],
    }, height=300, alt="Stacked bar chart of CGST, SGST and IGST paid on approved invoices per month.")

money = {c: money_col(c) for c in ("Taxable value", "CGST", "SGST", "IGST", "Total tax", "Invoice value")}
with st.card("Monthly totals", icon=":material/table_view:"):
    st.dataframe(rupees(df, *money), hide_index=True, width="stretch", column_config=money, alt="Monthly input tax totals.")
    st.download_button("Download GST summary (CSV)", df.to_csv(index=False), "gst_summary.csv", "text/csv",
                       icon=":material/download:")

ours = store().get_setting("company_gstin")
if not ours:
    st.info("Add your company GSTIN in Settings. InvoiceGuard will then warn you about invoices billed to another "
            "GSTIN, because their tax credit cannot be claimed by you.", icon=":material/info:")
    st.page_link("app_pages/settings.py", label="Open settings", icon=":material/settings:")
else:
    other = [r for r in rows if r["status"] == "approved" and r["invoice"].buyer_gstin
             and r["invoice"].buyer_gstin.upper() != ours.upper()]
    if other:
        st.warning(f"{len(other)} approved invoice(s) are billed to another GSTIN and are included above. "
                   "Check them before claiming credit: " + ", ".join(f"#{r['id']}" for r in other), icon=":material/warning:")
