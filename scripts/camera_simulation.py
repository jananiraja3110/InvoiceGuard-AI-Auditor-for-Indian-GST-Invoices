"""Simulate webcam captures of an invoice page and compare what the AI reads with the full-size file.

Run: python scripts/camera_simulation.py   (writes reports/camera_simulation.json)

A landscape 16:9 frame of the given height, a grey desk background, the page scaled to fill 95% of the frame height,
saved as JPEG quality 85 (what a browser camera capture produces). The reference is the result on the original file.
An item line counts as the same only if description, HSN, quantity, rate and amount are all the same.
"""
import json
import sys
import tempfile
from pathlib import Path

from PIL import Image

from invoiceguard.extraction.normalize import compact
from invoiceguard.pipeline import AuditPipeline
from invoiceguard.schemas import HEADER_FIELD_NAMES

SAMPLES = ["01_clean_invoice.png", "02_phone_photo_with_qr.jpg", "03_wrong_total.jpg", "05_unseen_layout.jpg"]
HEIGHTS = [480, 720, 1080]

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
work = Path(tempfile.mkdtemp())
p = AuditPipeline(model_dir=root / "models" / "layoutlmv3-invoice", db_path=work / "sim.db")
assert p.extractor_name == "layoutlmv3", p.extractor_name
fields = HEADER_FIELD_NAMES


def values(res):
    inv = res.invoice
    return {f: (str(getattr(inv, f)) if getattr(inv, f) is not None else None) for f in fields}


def item(i):
    return compact(i.description), i.hsn_sac, i.quantity, i.unit_price, i.amount


out = {}
for name in SAMPLES:
    src = root / "samples" / name
    ref = p.process_file(src, save=False)
    ref_vals = values(ref)
    page = Image.open(src).convert("RGB")
    ref_items = [item(i) for i in ref.invoice.line_items]
    row = {"reference_page_px": list(page.size), "reference_issues": [i.code for i in ref.issues], "reference_qr": ref.qr_status}
    for h in HEIGHTS:
        w = round(h * 16 / 9)
        frame = Image.new("RGB", (w, h), (120, 120, 118))
        ph = round(h * 0.95)
        pw = round(page.width * ph / page.height)
        frame.paste(page.resize((pw, ph), Image.LANCZOS), ((w - pw) // 2, (h - ph) // 2))
        f = work / f"{Path(name).stem}_{h}p.jpg"
        frame.save(f, quality=85)
        res = p.process_file(f, save=False)
        v = values(res)
        same = sum(v[k] == ref_vals[k] for k in fields if ref_vals[k] is not None)
        total = sum(ref_vals[k] is not None for k in fields)
        row[f"{h}p"] = {"fields_same_as_full_size": f"{same}/{total}",
                        "differs": [k for k in fields if ref_vals[k] is not None and v[k] != ref_vals[k]],
                        "item_lines_same_as_full_size": f"{sum(i in ref_items for i in map(item, res.invoice.line_items))}/{len(ref_items)}",
                        "issues": [i.code for i in res.issues], "review_fields": len(res.review_fields),
                        "qr": res.qr_status, "page_height_px": ph, "seconds": res.timings["total_s"]}
    out[name] = row
    print(name, json.dumps(row), flush=True)

(Path(sys.argv[2]) if len(sys.argv) > 2 else root / "reports" / "camera_simulation.json").write_text(json.dumps(out, indent=2))
