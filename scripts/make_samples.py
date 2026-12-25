"""Write a few synthetic demo invoices to samples/ for trying the UI and API.

Usage: python scripts/make_samples.py
"""

import random
from datetime import date
from pathlib import Path

from invoiceguard.synth.catalog import make_party, make_vendor
from invoiceguard.synth.degrade import degrade
from invoiceguard.synth.generator import make_invoice
from invoiceguard.synth.render import render

OUT = Path("samples")


def main():
    OUT.mkdir(exist_ok=True)
    rng = random.Random(2026)
    buyer = make_party(rng)
    cases = [
        ("01_clean_invoice.png", "T1", (), False, 0.0),
        ("02_phone_photo_with_qr.jpg", "T2", (), True, 1.0),
        ("03_wrong_total.jpg", "T5", ("wrong_total",), True, 1.0),
        ("04_invalid_gstin.png", "T4", ("bad_gstin",), False, 0.0),
        ("05_unseen_layout.jpg", "T6", (), True, 1.0),
    ]
    for name, template, errors, photo, qr in cases:
        vendor = make_vendor(rng, template)
        inv = make_invoice(rng, vendor, buyer, date(2026, 11, rng.randint(1, 28)), qr_prob=qr, errors=errors)
        img, words = render(inv)
        if photo:
            img, _ = degrade(img, words, rng, strength=0.8)
        img.save(OUT / name, **({"quality": 90} if name.endswith(".jpg") else {}))
        if name.startswith("01"):
            img.save(OUT / "06_same_invoice_as_pdf.pdf")  # a scanned-PDF copy: uploading both shows duplicate detection
    print(f"wrote {len(list(OUT.iterdir()))} files to {OUT}/")


if __name__ == "__main__":
    main()
