"""InvoiceGuard web app. Run from the project folder with: streamlit run src/invoiceguard/ui/app.py"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from invoiceguard.ui.common import model_available, store

st.set_page_config(page_title="InvoiceGuard", page_icon=":material/verified_user:", layout="wide")
ASSETS = Path(__file__).parent / "assets"
st.logo(str(ASSETS / "logo.svg"), size="large", icon_image=str(ASSETS / "icon.svg"))

pending = len(store().list("pending"))
review_title = f"Review queue ({pending})" if pending else "Review queue"

page = st.navigation({
    "": [
        st.Page("app_pages/dashboard.py", title="Dashboard", icon=":material/dashboard:", default=True,
                help="Key numbers at a glance: invoices waiting for review, money owed, overdue amounts and spend by supplier."),
    ],
    "Invoices": [
        st.Page("app_pages/scan.py", title="Scan invoice", icon=":material/photo_camera:",
                help="Upload PDFs or photos, or take a picture with the camera. The AI reads and checks each invoice."),
        st.Page("app_pages/review.py", title=review_title, icon=":material/fact_check:",
                help="Invoices waiting for a person: see the original, fix values, then approve or reject."),
        st.Page("app_pages/invoices.py", title="All invoices", icon=":material/receipt_long:",
                help="Search and filter every stored invoice, download originals, export to Excel or CSV, delete."),
    ],
    "Money": [
        st.Page("app_pages/payments.py", title="Payments", icon=":material/payments:",
                help="How much you owe each supplier, what is due or overdue, and record payments."),
        st.Page("app_pages/suppliers.py", title="Suppliers", icon=":material/storefront:",
                help="Every supplier with total spend, problems found and the prices they charged over time."),
        st.Page("app_pages/gst.py", title="GST summary", icon=":material/account_balance:",
                help="Input tax (CGST, SGST, IGST) on approved invoices by month, to match with GSTR-2B."),
    ],
    "Setup": [
        st.Page("app_pages/settings.py", title="Settings", icon=":material/settings:",
                help="Your company name and GSTIN, payment terms, AI review thresholds and data backup."),
    ],
})

with st.sidebar:
    company = store().get_setting("company_name")
    st.caption(f"{company} · AI auditor for GST invoices" if company else "AI auditor for Indian GST invoices")
    if model_available():
        st.badge("AI model: LayoutLMv3", color="green", icon=":material/memory:",
                 help="The fine-tuned model reads the invoices. It loads when you scan the first invoice.")
    else:
        st.badge("AI model not found: using basic rules", color="orange", icon=":material/warning:",
                 help="Put the trained model in models/layoutlmv3-invoice for full accuracy.")
    st.caption("An audit and data-entry assistant. It does not file GST returns or give tax advice.")

st.title(page.title.split(" (")[0], anchor=False)
page.run()
