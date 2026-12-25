from datetime import date

import pandas as pd
import streamlit as st

from invoiceguard import payables
from invoiceguard.ui.common import STATUS_BADGE, empty_state, inr, store

rows = store().list()
today = date.today()
st.caption(f"Today is {today:%d %B %Y}")

if not rows:
    empty_state("**Welcome.** Start by scanning your first invoice: upload a PDF or photo, or use the camera. "
                "InvoiceGuard reads it, checks the GST maths, GSTINs, duplicates and prices, and keeps track of what you owe.",
                link="app_pages/scan.py", link_label="Scan an invoice", icon=":material/waving_hand:")
    st.stop()

t = payables.totals(rows, today)
with st.container(horizontal=True):
    st.metric("Waiting for review", t["pending_review_count"], border=True, icon=":material/fact_check:",
              help="Invoices that a person must check before they count.")
    st.metric("Unpaid", inr(t["unpaid_total"]), border=True, icon=":material/account_balance_wallet:",
              help=f"{t['unpaid_count']} approved invoice(s) not paid yet.")
    st.metric("Overdue", inr(t["overdue_total"]), border=True, icon=":material/schedule:",
              help=f"{t['overdue_count']} unpaid invoice(s) past their due date.")
    st.metric("Due in the next 7 days", inr(t["due_7_days_total"]), border=True, icon=":material/event_upcoming:")
    st.metric("Paid this month", inr(t["paid_this_month_total"]), border=True, icon=":material/paid:")

with st.container(horizontal=True):
    if t["pending_review_count"]:
        st.page_link("app_pages/review.py", label=f"Review {t['pending_review_count']} invoice(s)", icon=":material/fact_check:")
    if t["overdue_count"]:
        st.page_link("app_pages/payments.py", label=f"Pay {t['overdue_count']} overdue invoice(s)", icon=":material/payments:")
    st.page_link("app_pages/scan.py", label="Scan a new invoice", icon=":material/photo_camera:")

left, right = st.columns(2)
sums = [s for s in payables.supplier_summaries(rows, today) if s.unpaid_total]
with left.container(border=True):
    st.markdown("**Unpaid by supplier**")
    if sums:
        df = pd.DataFrame({"Supplier": [s.supplier for s in sums[:10]],
                           "Overdue": [float(s.overdue_total) for s in sums[:10]],
                           "Not yet due": [float(s.unpaid_total - s.overdue_total) for s in sums[:10]]})
        st.echarts_chart({
            "dataset": {"source": df},
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "legend": {"top": 0},
            "grid": {"left": 8, "right": 16, "bottom": 8, "top": 32, "containLabel": True},
            "xAxis": {"type": "value", "name": "₹"},
            "yAxis": {"type": "category", "inverse": True},
            "series": [{"type": "bar", "stack": "a", "name": "Overdue", "barMaxWidth": 36, "color": "#EF4444",
                        "encode": {"y": "Supplier", "x": "Overdue"}},
                       {"type": "bar", "stack": "a", "name": "Not yet due", "barMaxWidth": 36, "color": "#3B82F6",
                        "encode": {"y": "Supplier", "x": "Not yet due"}}],
        }, height=320, alt="Horizontal stacked bar chart of the unpaid amount per supplier, split into overdue and not yet due.")
    else:
        st.success("Nothing to pay right now.", icon=":material/check_circle:")

with right.container(border=True):
    st.markdown("**How late are unpaid invoices?**")
    ag = payables.aging(rows, today)
    if any(ag.values()):
        short = {"Not yet due": "Not due yet", "1-30 days overdue": "1-30 days late", "31-60 days overdue": "31-60 days late",
                 "Over 60 days overdue": "60+ days late"}
        df = pd.DataFrame({"Age": [short[k] for k in ag], "Amount": [float(v) for v in ag.values()]})
        st.echarts_chart({
            "dataset": {"source": df},
            "tooltip": {"trigger": "axis"},
            "grid": {"left": 8, "right": 16, "bottom": 8, "top": 16, "containLabel": True},
            "xAxis": {"type": "category", "axisLabel": {"interval": 0}}, "yAxis": {"type": "value", "name": "₹"},
            "series": [{"type": "bar", "barMaxWidth": 56, "encode": {"x": "Age", "y": "Amount"},
                        "itemStyle": {"color": "#F59E0B"}}],
        }, height=320, alt="Bar chart of unpaid amounts grouped by how many days they are overdue.")
    else:
        st.success("No unpaid invoices.", icon=":material/check_circle:")

with st.container(border=True):
    st.markdown("**Latest invoices**")
    recent = pd.DataFrame([{"#": r["id"], "Supplier": r["invoice"].vendor_name, "Invoice no.": r["invoice"].invoice_number,
                            "Total": inr(r["invoice"].grand_total), "Status": STATUS_BADGE[r["status"]][0],
                            "Problems": sum(i["severity"] == "error" for i in r["result"].get("issues", []))}
                           for r in rows[:8]])
    st.dataframe(recent, hide_index=True, width="stretch", alt="The eight most recently added invoices.")
