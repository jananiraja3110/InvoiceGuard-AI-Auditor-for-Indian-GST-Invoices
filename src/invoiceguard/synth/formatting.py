"""Formatting helpers for synthetic invoices (amounts, amount in words, e-invoice QR payload)."""

from __future__ import annotations

import base64
import hashlib
import json
import random
from decimal import Decimal


def fmt_amount(value: Decimal, style: str) -> str:
    value = Decimal(value).quantize(Decimal("0.01"))
    if style == "plain":
        return f"{value:.2f}"
    if style == "western":
        return f"{value:,.2f}"
    # Indian grouping: 12,34,567.89
    whole, frac = f"{value:.2f}".split(".")
    neg = whole.startswith("-")
    whole = whole.lstrip("-")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        whole = ",".join(parts) + "," + tail
    return ("-" if neg else "") + whole + "." + frac


_ONES = ["", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve",
         "Thirteen", "Fourteen", "Fifteen", "Sixteen", "Seventeen", "Eighteen", "Nineteen"]
_TENS = ["", "", "Twenty", "Thirty", "Forty", "Fifty", "Sixty", "Seventy", "Eighty", "Ninety"]


def _two(n: int) -> str:
    return _ONES[n] if n < 20 else (_TENS[n // 10] + (" " + _ONES[n % 10] if n % 10 else ""))


def _three(n: int) -> str:
    h, r = divmod(n, 100)
    return " ".join(p for p in ((_ONES[h] + " Hundred") if h else "", _two(r) if r else "") if p)


def amount_in_words(value: Decimal) -> str:
    n = int(value)
    if n == 0:
        return "Rupees Zero Only"
    parts = []
    for div, name in ((10**7, "Crore"), (10**5, "Lakh"), (10**3, "Thousand")):
        q, n = divmod(n, div)
        if q:
            parts.append(f"{_three(q)} {name}")
    if n:
        parts.append(_three(n))
    return "Rupees " + " ".join(parts) + " Only"


def _b64url(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def einvoice_qr_payload(rng: random.Random, *, seller_gstin: str, buyer_gstin: str, doc_no: str, doc_date: str,
                        total: Decimal, item_count: int, main_hsn: str) -> str:
    """A JWT shaped like the NIC e-invoice signed QR. The signature is random bytes and shorter
    than a real one (so the QR stays readable at a small size); it cannot be verified."""
    irn = hashlib.sha256(f"{seller_gstin}{doc_no}{doc_date}".encode()).hexdigest()
    data = {"SellerGstin": seller_gstin, "BuyerGstin": buyer_gstin, "DocNo": doc_no, "DocTyp": "INV",
            "DocDt": doc_date, "TotInvVal": float(total), "ItemCnt": item_count, "MainHsnCode": main_hsn,
            "Irn": irn, "IrnDt": f"{doc_date} 12:00:00"}
    header = {"alg": "RS256", "typ": "JWT"}
    payload = {"data": json.dumps(data, separators=(",", ":")), "iss": "NIC"}
    sig = bytes(rng.getrandbits(8) for _ in range(32))
    return ".".join([_b64url(json.dumps(header).encode()), _b64url(json.dumps(payload).encode()), _b64url(sig)])
