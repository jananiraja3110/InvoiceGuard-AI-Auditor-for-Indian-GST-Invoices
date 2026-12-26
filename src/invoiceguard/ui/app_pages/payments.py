from datetime import date

import pandas as pd
import streamlit as st

from invoiceguard import payables
from invoiceguard.ui.common import date_col, empty_state, fmt_date, inr, money_col, pay_all_dialog, pay_dialog, rupees, store

today = date.today()
rows = store().list()
sums = payables.supplier_summaries(rows, today)
t = payables.totals(rows, today)

if not any(s.invoices for s in sums):
    msg = "No approved invoices yet. Approve invoices in the review queue and they appear here to pay."
    empty_state(msg, link="app_pages/review.py", link_label="Open the review queue", icon=":material/payments:")
    st.stop()

with st.grid(4, min_column_width=165):
    st.metric("Total unpaid", inr(t["unpaid_total"]), border=True, icon=":material/account_balance_wallet:", height="stretch")
    st.metric("Overdue", inr(t["overdue_total"]), border=True, icon=":material/schedule:", height="stretch",
              help=f"{t['overdue_count']} invoice(s) past the due date.")
    st.metric("Due in the next 7 days", inr(t["due_7_days_total"]), border=True, icon=":material/event_upcoming:", height="stretch")
    st.metric("Paid this month", inr(t["paid_this_month_total"]), border=True, icon=":material/paid:", height="stretch")

awaiting = sum(s.awaiting_review_count for s in sums)
if awaiting:
    st.info(f"{awaiting} invoice(s) are still waiting for review and are not counted here until approved.",
            icon=":material/hourglass_top:")

tab_sup, tab_due, tab_hist = st.tabs([":material/storefront: By supplier", ":material/event: Unpaid invoices",
                                      ":material/history: Payment history"])

with tab_sup:
    table = pd.DataFrame([{"Supplier": s.supplier, "GSTIN": s.supplier_gstin or "-", "Unpaid": float(s.unpaid_total),
                           "Overdue": float(s.overdue_total), "Unpaid invoices": s.unpaid_count,
                           "Next due": s.next_due, "Paid so far": float(s.paid_total),
                           "Waiting for review": float(s.awaiting_review_total)} for s in sums])
    with st.card("What you owe each supplier", icon=":material/account_balance_wallet:"):
        money = ("Unpaid", "Overdue", "Paid so far", "Waiting for review")
        st.dataframe(rupees(table, *money), hide_index=True, width="stretch", alt="Amount owed to each supplier.", placeholder="-",
                     column_config={c: money_col(c) for c in money} | {"Next due": date_col("Next due")})

    owed = [s for s in sums if s.unpaid_count]
    if owed:
        names = {s.supplier + (f" ({s.supplier_gstin})" if s.supplier_gstin else ""): s for s in owed}
        with st.card("Pay a supplier", icon=":material/payments:"):
            pick = st.selectbox("Supplier", list(names), key="pay_supplier", label_visibility="collapsed")
            s = names[pick]
            with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
                st.markdown(f"**{s.supplier}** · you owe **{inr(s.unpaid_total)}** on {s.unpaid_count} invoice(s)"
                            + (f" · :red[{inr(s.overdue_total)} overdue]" if s.overdue_total else ""))
                unpaid = [p for p in s.invoices if p.payment_status != "paid"]
                if st.button(f"Pay all {inr(s.unpaid_total)}", type="primary", icon=":material/payments:",
                             key=f"payall_{pick}"):
                    pay_all_dialog(s.supplier, [p.invoice_id for p in unpaid], s.unpaid_total)
            for p in sorted(unpaid, key=lambda p: (p.due_date or date.max)):
                late = p.days_overdue(today)
                with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute",
                                  key=f"igrow-{'red' if late else 'teal'}-{p.invoice_id}-pay"):
                    due = f":red[overdue by {late} day(s)]" if late else f"due {fmt_date(p.due_date)}"
                    st.markdown(f"#{p.invoice_id} · {p.invoice_number or 'no number'} · {fmt_date(p.invoice_date)} · "
                                f"**{inr(p.amount)}** · {due}")
                    if st.button("Pay", key=f"pay_{p.invoice_id}", icon=":material/payments:", size="small"):
                        pay_dialog(p.invoice_id)
    else:
        st.success("Every approved invoice is paid.", icon=":material/check_circle:")

with tab_due:
    unpaid = sorted((p for s in sums for p in s.invoices if p.payment_status != "paid"),
                    key=lambda p: (p.due_date or date.max))
    if unpaid:
        df = pd.DataFrame([{"#": p.invoice_id, "Supplier": p.supplier, "Invoice no.": p.invoice_number,
                            "Invoice date": p.invoice_date, "Due date": p.due_date, "Amount": float(p.amount),
                            "Days overdue": p.days_overdue(today)} for p in unpaid])
        with st.card("Unpaid invoices", icon=":material/event:", caption="Earliest due date first"):
            st.dataframe(rupees(df, "Amount"), hide_index=True, width="stretch", placeholder="-",
                         alt="Unpaid approved invoices, earliest due date first.",
                         column_config={"Amount": money_col("Amount"), "Invoice date": date_col("Invoice date"),
                                        "Due date": date_col("Due date")})
            st.markdown("**Ageing:** " + " · ".join(f"{k}: **{inr(v)}**" for k, v in payables.aging(rows, today).items()))
            st.download_button("Download payment list (CSV)", df.to_csv(index=False), "payment_list.csv", "text/csv",
                               icon=":material/download:", help="Unpaid invoices with due dates, for your bank or accountant.")
    else:
        st.success("Nothing unpaid.", icon=":material/check_circle:")

with tab_hist:
    paid = sorted((p for s in sums for p in s.invoices if p.payment_status == "paid"),
                  key=lambda p: p.paid_on or date.min, reverse=True)
    if paid:
        df = pd.DataFrame([{"#": p.invoice_id, "Paid on": p.paid_on, "Supplier": p.supplier,
                            "Invoice no.": p.invoice_number, "Amount": float(p.amount), "Mode": p.payment_mode or "-",
                            "Reference": p.payment_ref or "-"} for p in paid])
        with st.card("Payment history", icon=":material/history:", caption="Newest first"):
            st.dataframe(rupees(df, "Amount"), hide_index=True, width="stretch", alt="Payments recorded, newest first.",
                         placeholder="-", column_config={"Amount": money_col("Amount"), "Paid on": date_col("Paid on")})
            st.download_button("Download payment history (CSV)", df.to_csv(index=False), "payment_history.csv", "text/csv",
                               icon=":material/download:")
        by_id = {p.invoice_id: p for p in paid}
        with st.expander("Undo a payment recorded by mistake", icon=":material/undo:"):
            undo = st.selectbox("Payment", list(by_id), key="undo_pick",
                                format_func=lambda i: f"#{i} · {by_id[i].supplier} · {inr(by_id[i].amount)} · "
                                                      f"paid {fmt_date(by_id[i].paid_on)}")
            if st.button("Mark as unpaid", icon=":material/undo:"):
                store().mark_unpaid(undo)
                st.toast(f"Invoice #{undo} is unpaid again", icon=":material/undo:")
                st.rerun()
    else:
        st.info("No payments recorded yet.", icon=":material/info:")
