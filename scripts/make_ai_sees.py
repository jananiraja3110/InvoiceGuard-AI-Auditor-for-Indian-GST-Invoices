"""Draw the model's word labels on one held-out T7 photo, for docs/img/ai_sees_T7.jpg."""

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

from invoiceguard.extraction.layoutlm import LayoutLMExtractor

COLORS = {"VENDOR_NAME": "#e0115f", "VENDOR_GSTIN": "#7b2ff7", "BUYER_GSTIN": "#0a8f6a", "INVOICE_NO": "#d97706",
          "INVOICE_DATE": "#d97706"}
ITEM, AMOUNT, OTHER = "#1d4ed8", "#0b1f4b", "#b8bfcc"

model = sys.argv[1] if len(sys.argv) > 1 else "models/layoutlmv3-invoice"
rec = json.loads(Path("data/processed/test_unseen2_photo.jsonl").read_text(encoding="utf-8").splitlines()[0])
img = Image.open(rec["image"]).convert("RGB")
labels, _ = LayoutLMExtractor(model).label_words(img, [w["text"] for w in rec["words"]], [w["box"] for w in rec["words"]])
d = ImageDraw.Draw(img)
for w, lab in zip(rec["words"], labels, strict=True):
    c = COLORS.get(lab) or (ITEM if lab.startswith("ITEM_") else OTHER if lab == "O" else AMOUNT)
    x0, y0, x1, y1 = w["box"]
    d.rectangle([x0 - 3, y0 - 3, x1 + 3, y1 + 3], outline=c, width=2 if lab == "O" else 4)
img = img.crop((0, 0, img.width, min(img.height, 1250)))
img = img.resize((820, int(img.height * 820 / img.width)), Image.LANCZOS)
img.save("docs/img/ai_sees_T7.jpg", quality=82, optimize=True)
print("saved docs/img/ai_sees_T7.jpg from", rec["id"], "using", model)
