from datetime import date

import pandas as pd
import streamlit as st

from invoiceguard import payables
from invoiceguard.ui import look
from invoiceguard.ui.common import STATUS_BADGE, amount, empty_state, inr, money_col, rupees, status_column, store
from invoiceguard.ui.workspace import describe

rows = store().list()
today = date.today()

if not rows:
    with st.container(key="igcard-steps"):
        st.html(look.head("How InvoiceGuard works") + look.steps([
            ("photo_camera", "1. Scan", "Upload a PDF or photo, or use the camera. The AI reads every field."),
            ("fact_check", "2. Review", "GST maths, GSTINs, duplicates and prices are checked. You fix and approve."),
            ("payments", "3. Pay", "See what you owe each supplier, what is late, and record payments."),
        ]))
    empty_state("**Welcome.** Scan your first invoice and this page fills with your numbers. No invoice at hand? "
                "Choose *Try a sample* on the next page.",
                link="app_pages/scan.py", link_label="Scan an invoice", icon=":material/waving_hand:")
    st.stop()

t = payables.totals(rows, today)
with st.grid(5, min_column_width=165):
    st.metric("Waiting for review", t["pending_review_count"], border=True, icon=":material/fact_check:", height="stretch",
              help="Invoices that a person must check before they count.")
    st.metric("Unpaid", inr(t["unpaid_total"]), border=True, icon=":material/account_balance_wallet:", height="stretch",
              help=f"{t['unpaid_count']} approved invoice(s) not paid yet.")
    st.metric("Overdue", inr(t["overdue_total"]), border=True, icon=":material/schedule:", height="stretch",
              help=f"{t['overdue_count']} unpaid invoice(s) past their due date.")
    st.metric("Due in the next 7 days", inr(t["due_7_days_total"]), border=True, icon=":material/event_upcoming:", height="stretch")
    st.metric("Paid this month", inr(t["paid_this_month_total"]), border=True, icon=":material/paid:", height="stretch")


def _worst(r) -> str:
    sev = {i.get("severity") for i in r["result"].get("issues") or []}
    return "error" if "error" in sev else "warning" if "warning" in sev else "clean"


main, side = st.columns([2.75, 1])
with main:
    a, b = st.columns(2)
    sums = [s for s in payables.supplier_summaries(rows, today) if s.unpaid_total]
    with a.card("Unpaid by supplier", icon=":material/storefront:"):
        if sums:
            df = pd.DataFrame({"Supplier": [s.supplier for s in sums[:8]],
                               "Overdue": [float(s.overdue_total) for s in sums[:8]],
                               "Not yet due": [float(s.unpaid_total - s.overdue_total) for s in sums[:8]]})
            st.echarts_chart({
                "dataset": {"source": df},
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                "legend": {"top": 0},
                "grid": {"left": 8, "right": 24, "bottom": 8, "top": 32, "containLabel": True},
                "xAxis": {"type": "value", "name": "₹", "splitNumber": 3},
                "yAxis": {"type": "category", "inverse": True},
                "series": [{"type": "bar", "stack": "a", "name": n, "barMaxWidth": 22, "color": c,
                            "itemStyle": {"borderRadius": [0, 4, 4, 0]}, "encode": {"y": "Supplier", "x": n}}
                           for n, c in (("Overdue", look.LATEST), ("Not yet due", look.NOT_DUE))],
            }, height=230, alt="Horizontal stacked bar chart of the unpaid amount per supplier, split into overdue and not yet due.")
        else:
            st.success("Nothing to pay right now.", icon=":material/check_circle:")

    with b.card("How late are unpaid invoices?", icon=":material/schedule:"):
        ag = payables.aging(rows, today)
        if any(ag.values()):
            short = {"Not yet due": "Not due yet", "1-30 days overdue": "1-30 days", "31-60 days overdue": "31-60 days",
                     "Over 60 days overdue": "60+ days"}
            colours = [look.NOT_DUE, look.LATE, look.LATER, look.LATEST]
            st.echarts_chart({
                "tooltip": {"trigger": "axis"},
                "grid": {"left": 8, "right": 16, "bottom": 8, "top": 32, "containLabel": True},
                "xAxis": {"type": "category", "data": [short[k] for k in ag], "axisLabel": {"interval": 0}},
                "yAxis": {"type": "value", "name": "₹", "splitNumber": 3},
                "series": [{"type": "bar", "name": "Unpaid", "barMaxWidth": 24,
                            "data": [{"value": float(v), "itemStyle": {"color": c, "borderRadius": [4, 4, 0, 0]}}
                                     for v, c in zip(ag.values(), colours, strict=True)]}],
            }, height=230, alt="Bar chart of unpaid amounts grouped by how many days they are overdue.")
        else:
            st.success("No unpaid invoices.", icon=":material/check_circle:")

    with st.card("Latest invoices", icon=":material/receipt_long:"):
        recent = pd.DataFrame([{"#": r["id"], "Supplier": r["invoice"].vendor_name, "Invoice no.": r["invoice"].invoice_number,
                                "Total": amount(r),
                                "Status": [STATUS_BADGE[r["status"]][0]],
                                "Problems": sum(i.get("severity") == "error" for i in r["result"].get("issues") or [])}
                               for r in rows[:7]])
        st.dataframe(rupees(recent, "Total"), hide_index=True, width="stretch", alt="The most recently added invoices.", placeholder="-",
                     column_config={"#": st.column_config.NumberColumn("#", width=40), "Total": money_col("Total"),
                                    "Status": status_column()})
        with st.container(horizontal=True):
            if t["pending_review_count"]:
                st.page_link("app_pages/review.py", label=f"Review {t['pending_review_count']} invoice(s)", icon=":material/fact_check:")
            if t["overdue_count"]:
                st.page_link("app_pages/payments.py", label=f"Pay {t['overdue_count']} overdue invoice(s)", icon=":material/payments:")
            st.page_link("app_pages/scan.py", label="Scan a new invoice", icon=":material/photo_camera:")

with side:
    kept = [_worst(r) for r in rows if r["status"] != "rejected"]
    clean, warn, bad = (kept.count(k) for k in ("clean", "warning", "error"))
    with st.container(key="igcard-health"):
        st.html(look.head("Invoice checks") + look.ring_with_legend(
            look.split_ring(clean, warn, bad, f"{clean}/{len(kept)}", "Clean",
                            label=f"{clean} of {len(kept)} invoices are clean, {warn} have warnings, {bad} have problems"),
            look.legend([("green", "Clean", clean), ("amber", "Warnings", warn), ("red", "Problems", bad)]),
            "Rejected invoices are not counted."))
    names = {r["id"]: r["invoice"].vendor_name or "Unknown supplier" for r in rows}
    log = store().events(limit=6)
    with st.container(key="igcard-activity", height="stretch"):
        events = []
        for e in log:
            d = describe(e)
            events.append(d._replace(title=f"{d.title} · #{e['invoice_id']}",
                                     detail=names.get(e["invoice_id"], "") + (f" · {d.detail}" if d.detail else "")))
        st.html(look.head("Recent activity") + (look.timeline(events) if events else
                                                '<div class="ig-foot">Nothing recorded yet.</div>'))
