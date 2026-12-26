import io
from contextlib import nullcontext
from pathlib import Path

import streamlit as st
from PIL import Image

from invoiceguard.ui import look
from invoiceguard.ui.common import UPLOAD_TYPES, ai_confidence, camera_file_name, invoice_label, process_upload, store
from invoiceguard.ui.workspace import verdict, workspace

# In a test with webcam-sized frames, 1080p captures read the same as the full-size files (header fields and item lines)
# and 720p ones did not (scripts/camera_simulation.py, reports/camera_simulation.json).
LOW_RES = 1000
SAMPLE_DIR = Path(__file__).resolve().parents[4] / "samples"
SAMPLES = {"01_clean_invoice.png": "A clean invoice", "02_phone_photo_with_qr.jpg": "A phone photo with an e-invoice QR code",
           "03_wrong_total.jpg": "An invoice with a wrong total", "04_invalid_gstin.png": "An invoice with a wrong GSTIN",
           "05_unseen_layout.jpg": "A layout the AI never saw in training",
           "06_same_invoice_as_pdf.pdf": "The clean invoice again as a PDF (a duplicate)"}
samples = [n for n in SAMPLES if (SAMPLE_DIR / n).exists()]

ICONS = {"Upload files": ":material/upload_file: ", "Take photo": ":material/photo_camera: ", "Try a sample": ":material/science: "}
mode = st.segmented_control("How do you want to add the invoice?", list(ICONS)[:None if samples else 2], default="Upload files",
                            required=True, key="scan_mode", format_func=lambda m: ICONS[m] + m, size="large",
                            label_visibility="collapsed")

files: list[tuple[str, bytes]] = []
progress = nullcontext()  # where "Reading..." appears: below the card, or next to the photo
with st.container(key="igcard-scan"):
    if mode == "Upload files":
        ups = st.file_uploader("Invoice files (PDF, JPG, PNG or WEBP, up to 15 MB each)", type=UPLOAD_TYPES,
                               accept_multiple_files=True, key="scan_files",
                               help="You can select many files at once. On a phone this also offers the camera.")
        files = [(u.name, u.getvalue()) for u in ups or []]
    elif mode == "Take photo":
        # Large before the photo is taken, small afterwards, so the result below is close.
        camera, progress = st.columns([1, 2] if st.session_state.get("scan_camera") else [2, 1], gap="medium")
        shot = camera.camera_input("Point the camera at the invoice and take a picture", key="scan_camera", resolution="1080p")
        with progress:
            if shot is None:
                st.html(look.head("Tips for a good photo"))
                st.markdown("- Lay the invoice flat in good light, without shadows.\n"
                            "- Fill the frame with the page and hold it straight in front of the camera.\n"
                            "- A Full HD (1080p) camera works well. With a smaller laptop camera, small text is misread: "
                            "take the photo with your phone and use **Upload files** instead.\n"
                            "- For invoices with several pages, upload a PDF.")
            else:
                names = st.session_state.setdefault("camera_names", {})
                data = shot.getvalue()
                key = hash(data)
                names.setdefault(key, camera_file_name())  # one stable name per picture
                files = [(names[key], data)]
                try:
                    height = Image.open(io.BytesIO(data)).height
                except Exception:
                    height = None
                st.html(look.head("Photo taken"))
                if height and height < LOW_RES:
                    st.warning(f"This photo is only {height} pixels high, so small text may be misread. Check the values "
                               "carefully, or take the photo with your phone and upload it.", icon=":material/photo_size_select_small:")
                st.caption("To add another invoice, clear the photo and take a new one.")
    else:
        with st.container(horizontal=True, vertical_alignment="bottom"):
            pick = st.selectbox("Sample invoice (made-up data)", samples, format_func=SAMPLES.get, key="scan_sample")
            if st.button("Read this sample", type="primary", icon=":material/document_scanner:"):
                st.session_state["sample"] = pick
        if name := st.session_state.get("sample"):
            files = [(name, (SAMPLE_DIR / name).read_bytes())]
        st.caption("The sample is saved like a real invoice. Delete it in All invoices when you are done.")

rows = []
for name, data in files:
    with progress, st.spinner(f"Reading {name}... (about 4 seconds a page)"):
        done = process_upload(name, data)
    row = store().get(done["invoice_id"]) if done["invoice_id"] is not None else None
    if done["error"]:
        st.error(f"**{name}** could not be read: {done['error']}", icon=":material/broken_image:")
    elif row is None:  # deleted after it was scanned
        st.info(f"{name} was deleted.", icon=":material/delete:")
    else:
        rows.append(row)

if len(rows) == 1:
    row = rows[0]
    if row["status"] == "pending":
        workspace(row)
    else:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.html(look.head(invoice_label(row), look.pill(verdict(row)[1], verdict(row)[0])), width="content")
            st.page_link("app_pages/payments.py", label="Go to payments", icon=":material/payments:")
        workspace(row, editable=False)
elif rows:
    # Several files: one line each. The full screen opens in the review queue.
    with st.container(key="igcard-scanned"):
        st.html(look.head("Just added", look.pill(f"{len(rows)} invoices")))
        for row in rows:
            tone, text = verdict(row)
            conf = ai_confidence(row)
            with st.container(horizontal=True, vertical_alignment="center", key=f"igrow-{tone}-{row['id']}-scanned"):
                st.html(f'<div class="ig-label wide">{look.icon("description")}{look.escape(invoice_label(row))}</div>')
                st.html(look.pill(f"AI {conf:.0%}" if conf is not None else "Checked") + " " + look.pill(text, tone), width="content")
                if row["status"] == "pending" and st.button("Review", key=f"open_{row['id']}", icon=":material/fact_check:", size="small"):
                    st.session_state["review_pick"] = row["id"]
                    st.switch_page("app_pages/review.py")
else:
    with st.container(key="igcard-steps"):
        st.html(look.head("What happens next") + look.steps([
            ("document_scanner", "The AI reads it", "About 4 seconds a page. For the first invoice the AI model must load, which takes 10 seconds to 2 minutes more."),
            ("rule", "Every value is checked", "GST maths, GSTIN check digits, the e-invoice QR code, duplicates and unusual prices."),
            ("fact_check", "You decide", "The result appears here. Fix what is wrong, then approve or reject. Only approved invoices can be paid."),
        ]))
