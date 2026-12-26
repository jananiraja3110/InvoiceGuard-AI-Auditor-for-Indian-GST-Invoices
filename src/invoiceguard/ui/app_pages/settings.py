from pathlib import Path

import pandas as pd
import streamlit as st

from invoiceguard.extraction.normalize import normalize_gstin
from invoiceguard.ui.common import FIELD_LABELS, model_available, store, thresholds
from invoiceguard.validation.gstin import is_valid_gstin

cur = store().settings()
left, right = st.columns([1.1, 1])

with left, st.form("settings_form"):
    st.markdown("**Your company**")
    name = st.text_input("Company name", value=cur["company_name"], max_chars=100)
    gstin = st.text_input("Company GSTIN", value=cur["company_gstin"], max_chars=15,
                          help="Invoices billed to a different GSTIN get a warning, because you cannot claim their tax credit.")
    st.markdown("**Payments**")
    terms = st.number_input("Payment terms (days after the invoice date)", min_value=0, max_value=365, step=1,
                            value=int(cur["payment_terms_days"]),
                            help="Sets the due date of new invoices. You can still change each due date on the Payments page.")
    saved = st.form_submit_button("Save settings", type="primary", icon=":material/save:")

if saved:
    g = normalize_gstin(gstin)[0] if gstin.strip() else ""
    if gstin.strip() and not is_valid_gstin(g):
        left.error("That GSTIN is not valid. Check the 15 characters and try again.", icon=":material/error:")
    else:
        store().set_setting("company_name", name.strip())
        store().set_setting("company_gstin", g or "")
        store().set_setting("payment_terms_days", str(int(terms)))
        st.toast("Settings saved", icon=":material/check:")
        st.rerun()

t = thresholds()
with right.card("How the AI decides what needs review", icon=":material/psychology:", height="content"):
    reader = "the fine-tuned LayoutLMv3 model" if model_available() else "basic keyword rules (no model found)"
    st.markdown(f"Invoices are read by **{reader}**. A field is sent to a person when the AI's confidence is "
                "below its threshold (chosen on validation data), when it is missing, or when a check fails. Values "
                "confirmed by the e-invoice QR are accepted.")
    th = {FIELD_LABELS.get(k, k.replace("_", " ").capitalize()): v for k, v in t.per_field.items()}
    th["Other fields"] = t.default
    st.dataframe(pd.DataFrame({"Field": list(th), "Threshold": list(th.values())}), hide_index=True,
                 alt="Confidence threshold for each field.")

with right.card("Backup", icon=":material/backup:", height="content"):
    db = Path(store().path)
    st.markdown(f"All data is stored on this computer in `{db.name}`. Download a copy now and then.")
    if db.exists():
        st.download_button("Download backup", db.read_bytes(), file_name="invoiceguard_backup.db",
                           icon=":material/download:")
