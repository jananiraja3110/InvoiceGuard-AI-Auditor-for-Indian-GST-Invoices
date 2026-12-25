"""E-invoice QR code: decode it and cross-check its fields against the extracted invoice.

The signed QR on a GST e-invoice is a JWT whose payload carries SellerGstin, BuyerGstin, DocNo,
DocDt, TotInvVal and more. We decode the payload only. The NIC signature is NOT verified (that needs
the IRP public key), so the QR is a strong consistency check, not proof of authenticity.
"""

from __future__ import annotations

import base64
import json
from datetime import datetime
from decimal import Decimal

import cv2
import numpy as np
from PIL import Image

from invoiceguard.extraction.normalize import compact
from invoiceguard.schemas import Invoice, Issue, Severity


def decode_qr(image: Image.Image) -> str | None:
    """Try OpenCV's ArUco-based detector first (it reads clean renders the standard one misses),
    then the standard detector, each at 1x and 2x scale."""
    gray = np.array(image.convert("L"))
    scaled = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    for detector in (cv2.QRCodeDetectorAruco(), cv2.QRCodeDetector()):
        for img in (gray, scaled):
            try:
                text, _, _ = detector.detectAndDecode(img)
            except cv2.error:
                text = ""
            if text:
                return text
    return None


def parse_einvoice_payload(token: str) -> dict | None:
    parts = token.split(".")
    if len(parts) != 3:
        return None
    try:
        body = json.loads(base64.urlsafe_b64decode(parts[1] + "=" * (-len(parts[1]) % 4)))
        data = body.get("data")
        return json.loads(data) if isinstance(data, str) else data
    except (ValueError, json.JSONDecodeError):
        return None


def _compare(inv: Invoice, qr: dict) -> list[tuple[str, object, object, bool]]:
    """(field, printed value, QR value, equal) for every field both the invoice and the QR carry."""
    out = []
    if qr.get("SellerGstin") and inv.vendor_gstin:
        out.append(("vendor_gstin", inv.vendor_gstin, qr["SellerGstin"], qr["SellerGstin"] == inv.vendor_gstin))
    if qr.get("BuyerGstin") and inv.buyer_gstin:
        out.append(("buyer_gstin", inv.buyer_gstin, qr["BuyerGstin"], qr["BuyerGstin"] == inv.buyer_gstin))
    if qr.get("DocNo") and inv.invoice_number:
        out.append(("invoice_number", inv.invoice_number, qr["DocNo"], compact(qr["DocNo"]) == compact(inv.invoice_number)))
    if qr.get("DocDt") and inv.invoice_date:
        try:
            qd = datetime.strptime(qr["DocDt"], "%d/%m/%Y").date()
            out.append(("invoice_date", inv.invoice_date.isoformat(), qd.isoformat(), qd == inv.invoice_date))
        except ValueError:
            pass
    if qr.get("TotInvVal") is not None and inv.grand_total is not None:
        try:
            q_total = Decimal(str(qr["TotInvVal"]))
            out.append(("grand_total", inv.grand_total, qr["TotInvVal"], abs(q_total - inv.grand_total) <= Decimal("1.00")))
        except ArithmeticError:
            pass
    return out


def cross_check(inv: Invoice, qr: dict) -> list[Issue]:
    return [Issue(code="QR_MISMATCH", field=field, severity=Severity.ERROR,
                  message=f"{field}: invoice shows '{printed}', e-invoice QR says '{in_qr}'")
            for field, printed, in_qr, equal in _compare(inv, qr) if not equal]


def qr_confirmed(inv: Invoice, qr: dict | None) -> set[str]:
    """Fields whose extracted value matches the decoded e-invoice QR."""
    if not qr:
        return set()
    return {field for field, _, _, equal in _compare(inv, qr) if equal}
