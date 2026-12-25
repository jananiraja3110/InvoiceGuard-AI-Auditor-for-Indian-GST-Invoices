import io

import streamlit as st
from PIL import Image

from invoiceguard.ui.common import (UPLOAD_TYPES, camera_file_name, invoice_label, process_upload, review_form,
                                    show_document, show_findings, status_badge, store)

# In a test with webcam-sized frames, 1080p captures read the same as the full-size files and 720p ones did not
# (scripts/camera_simulation.py, reports/camera_simulation.json).
LOW_RES = 1000

st.caption("Add invoices by uploading files or taking a photo. Each one is read by the AI, checked, and saved "
           "as *waiting for review*.")

mode = st.segmented_control("How do you want to add the invoice?", ["Upload files", "Take photo"],
                            default="Upload files", required=True, key="scan_mode",
                            format_func=lambda m: (":material/upload_file: " if m == "Upload files" else ":material/photo_camera: ") + m)

files: list[tuple[str, bytes]] = []
if mode == "Upload files":
    ups = st.file_uploader("Invoice files (PDF, JPG, PNG or WEBP, up to 15 MB each)", type=UPLOAD_TYPES,
                           accept_multiple_files=True, key="scan_files",
                           help="You can select many files at once. On a phone this also offers the camera.")
    files = [(u.name, u.getvalue()) for u in ups or []]
else:
    with st.expander("Tips for a good photo", icon=":material/lightbulb:"):
        st.markdown("- Lay the invoice flat in good light, without shadows.\n"
                    "- Fill the frame with the page and hold it straight in front of the camera.\n"
                    "- A Full HD (1080p) camera works well. With a smaller laptop camera, small text is misread: "
                    "take the photo with your phone and use **Upload files** instead.\n"
                    "- For invoices with several pages, upload a PDF.")
    shot = st.camera_input("Point the camera at the invoice and take a picture", key="scan_camera", resolution="1080p")
    if shot is not None:
        names = st.session_state.setdefault("camera_names", {})
        data = shot.getvalue()
        key = hash(data)
        names.setdefault(key, camera_file_name())  # one stable name per picture
        files = [(names[key], data)]
        try:
            height = Image.open(io.BytesIO(data)).height
        except Exception:
            height = None
        if height and height < LOW_RES:
            st.warning(f"This photo is only {height} pixels high, so small text may be misread. Check the values "
                       "carefully, or take the photo with your phone and upload it.", icon=":material/photo_size_select_small:")
        st.caption("To add another invoice, clear the photo above and take a new one.")

for name, data in files:
    with st.spinner(f"Reading {name}... (about 4 seconds a page)"):
        done = process_upload(name, data)
    if done["error"]:
        st.error(f"**{name}** could not be read: {done['error']}", icon=":material/broken_image:")
        continue
    row = store().get(done["invoice_id"])
    if row is None:  # deleted after it was scanned
        st.info(f"{name} was deleted.", icon=":material/delete:")
        continue
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader(invoice_label(row), anchor=False)
            status_badge(row["status"])
        left, right = st.columns([1, 1.2])
        with left:
            show_document(row["id"])
        with right:
            show_findings(row)
            if row["status"] == "pending":
                review_form(row)
            else:
                st.page_link("app_pages/payments.py", label="Go to payments", icon=":material/payments:")

if not files:
    st.info("Nothing added yet. Files you add here appear below with the AI's findings.", icon=":material/info:")
