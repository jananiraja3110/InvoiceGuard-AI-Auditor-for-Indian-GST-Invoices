from collections import defaultdict
from decimal import Decimal

import pandas as pd
import streamlit as st

from invoiceguard.payables import supplier_keys
from invoiceguard.ui.common import STATUS_BADGE, date_col, empty_state, fmt_date, inr, money_col, store

rows = store().list()
if not rows:
    empty_state("No suppliers yet. They appear here once you scan invoices.", link="app_pages/scan.py",
                link_label="Scan an invoice", icon=":material/storefront:")
    st.stop()

keys = supplier_keys(rows)  # same grouping as the Payments page
groups: dict[str, list[dict]] = defaultdict(list)
for r in rows:
    groups[keys[r["id"]]].append(r)


def _name(rs):
    return next((r["invoice"].vendor_name for r in rs if r["invoice"].vendor_name), None) or "Unknown supplier"


summary = []
for key, rs in groups.items():
    approved = [r for r in rs if r["status"] == "approved"]
    dates = [r["invoice"].invoice_date for r in rs if r["invoice"].invoice_date]
    gstin = None if key == "unknown" or key.startswith("name:") else key
    summary.append({"key": key, "Supplier": _name(rs), "GSTIN": gstin or "-",
                    "Invoices": len(rs), "Approved spend": float(sum((r["invoice"].grand_total or Decimal(0) for r in approved), Decimal(0))),
                    "Problems found": sum(i["severity"] == "error" for r in rs for i in r["result"].get("issues", [])),
                    "Duplicates caught": sum(bool(r["result"].get("duplicates")) for r in rs),
                    "Last invoice": max(dates) if dates else None})
df = pd.DataFrame(summary).sort_values("Approved spend", ascending=False)
st.dataframe(df.drop(columns="key"), hide_index=True, width="stretch", alt="Suppliers with spend and problems found.",
             placeholder="-", column_config={"Approved spend": money_col("Approved spend"), "Last invoice": date_col("Last invoice")})

labels = {f"{s['Supplier']} ({s['GSTIN']})": s["key"] for s in df.to_dict("records")}
pick = st.selectbox("Supplier details", list(labels), key="supplier_pick")
rs = groups[labels[pick]]

c1, c2 = st.columns(2)
with c1.container(border=True):
    st.markdown("**Invoices**")
    st.dataframe(pd.DataFrame([{"#": r["id"], "Invoice no.": r["invoice"].invoice_number,
                                "Date": fmt_date(r["invoice"].invoice_date), "Total": inr(r["invoice"].grand_total),
                                "Status": STATUS_BADGE[r["status"]][0],
                                "Payment": r["payment_status"].capitalize() if r["status"] == "approved" else "-"}
                               for r in rs]), hide_index=True, width="stretch", alt=f"Invoices from {pick}.", placeholder="-")
with c2.container(border=True):
    st.markdown("**Prices charged** (approved invoices)")
    prices = [{"Item": it.description, "Date": r["invoice"].invoice_date, "Rate": float(it.unit_price)}
              for r in rs if r["status"] == "approved" for it in r["invoice"].line_items
              if it.description and it.unit_price is not None]
    if prices:
        pdf = pd.DataFrame(prices).sort_values(["Item", "Date"])
        st.dataframe(pdf, hide_index=True, width="stretch", alt=f"Unit prices charged by {pick} over time.",
                     placeholder="-", column_config={"Rate": money_col("Rate"), "Date": date_col("Date")})
        st.caption("InvoiceGuard warns you when a new invoice charges much more than these past prices.")
    else:
        st.caption("No approved line items yet.")
