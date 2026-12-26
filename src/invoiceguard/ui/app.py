"""InvoiceGuard web app. Run from the project folder with: streamlit run src/invoiceguard/ui/app.py"""

from __future__ import annotations

import streamlit as st

from invoiceguard.ocr import full_speed
from invoiceguard.ui import look
from invoiceguard.ui.common import average_confidence, model_available, store

st.set_page_config(page_title="InvoiceGuard", page_icon=":material/verified_user:", layout="wide", initial_sidebar_state=240)
full_speed()
look.load_style()
st.logo(str(look.ASSETS / "logo.svg"), size="large", icon_image=str(look.ASSETS / "icon.svg"))

pending = store().list("pending")
review_title = f"Review queue ({len(pending)})" if pending else "Review queue"

page = st.navigation([
    st.Page("app_pages/dashboard.py", title="Dashboard", icon=":material/home:", default=True,
            help="Key numbers at a glance: invoices waiting for review, money owed, overdue amounts and spend by supplier."),
    st.Page("app_pages/scan.py", title="Scan invoice", icon=":material/photo_camera:",
            help="Upload PDFs or photos, or take a picture with the camera. The AI reads and checks each invoice."),
    st.Page("app_pages/review.py", title=review_title, icon=":material/fact_check:",
            help="Invoices waiting for a person: see the original, fix values, then approve or reject."),
    st.Page("app_pages/invoices.py", title="All invoices", icon=":material/receipt_long:",
            help="Search and filter every stored invoice, download originals, export to Excel or CSV, delete."),
    st.Page("app_pages/payments.py", title="Payments", icon=":material/payments:",
            help="How much you owe each supplier, what is due or overdue, and record payments."),
    st.Page("app_pages/suppliers.py", title="Suppliers", icon=":material/storefront:",
            help="Every supplier with total spend, problems found and the prices they charged over time."),
    st.Page("app_pages/gst.py", title="GST summary", icon=":material/account_balance:",
            help="Input tax (CGST, SGST, IGST) on approved invoices by month, to match with GSTR-2B."),
    st.Page("app_pages/settings.py", title="Settings", icon=":material/settings:",
            help="Your company name and GSTIN, payment terms, AI review thresholds and data backup."),
])
GROUPS = {"scan": "Invoices", "review": "Invoices", "invoices": "Invoices", "payments": "Money", "suppliers": "Money", "gst": "Money"}

with st.sidebar:
    st.html(look.status_card(model_available(), average_confidence(pending), len(pending)))
    st.html('<div class="ig-disclaimer">An audit and data-entry assistant. It does not file GST returns or give tax advice.</div>')

# The top bar: where you are on the left, the AI model and two shortcuts on the right.
with st.container(horizontal=True, vertical_alignment="center", key="igtop"):
    company = store().get_setting("company_name")
    group = GROUPS.get(page.url_path)
    st.html(look.crumbs(company or "InvoiceGuard", *([group] if group else [])), width="content")
    st.title(page.title.split(" (")[0], anchor=False, width="content")
    st.space("stretch")
    st.html(look.model_pill("LayoutLMv3" if model_available() else "Basic rules", model_available()), width="content")
    st.page_link("app_pages/review.py", label=str(len(pending)), icon=":material/notifications:",
                 help=f"{len(pending)} invoice(s) waiting for review")
    st.page_link("app_pages/settings.py", label="Settings", icon=":material/tune:", help="Company, payment terms and backup")
page.run()
