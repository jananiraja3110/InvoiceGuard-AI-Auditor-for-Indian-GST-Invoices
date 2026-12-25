"""Duplicate-invoice detection.

A duplicate is the same invoice entered twice (re-scanned, or forwarded as a photo and a PDF).
The hard case is a *recurring* invoice: same vendor, same items and amount every month, but a new
invoice number and date. Pure text similarity cannot tell those apart, so the decision is driven by
key fields (vendor, invoice number, amount, date) with OCR-tolerant matching. Text embeddings are an
optional extra signal; scripts/evaluate.py compares the approaches.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

from rapidfuzz import fuzz

from invoiceguard.extraction.normalize import compact


@dataclass
class InvoiceRef:
    id: str
    vendor_gstin: str | None
    vendor_name: str | None
    invoice_number: str | None
    invoice_date: date | None
    grand_total: Decimal | None
    text: str = ""
    embedding: list[float] | None = field(default=None, repr=False)


@dataclass
class DuplicateMatch:
    other_id: str
    score: float
    reasons: list[str]
    kind: str  # "duplicate" or "possible_duplicate"


def _digits(s: str | None) -> str:
    return re.sub(r"\D", "", s or "")


def same_vendor(a: InvoiceRef, b: InvoiceRef) -> bool:
    if a.vendor_gstin and b.vendor_gstin and len(a.vendor_gstin) == 15 == len(b.vendor_gstin):
        # one OCR slip in a GSTIN should not hide a duplicate
        return fuzz.ratio(a.vendor_gstin, b.vendor_gstin) >= 93
    return fuzz.ratio(compact(a.vendor_name), compact(b.vendor_name)) >= 90


def number_match(a: str | None, b: str | None) -> float:
    """1.0 for the same invoice number, allowing OCR look-alike slips (O/0, I/1) in letters.
    Numeric parts must agree, because consecutive invoices differ only in their digits."""
    if not a or not b:
        return 0.0
    da, db = _digits(a), _digits(b)
    if da != db:
        return 0.0
    return fuzz.ratio(compact(a), compact(b)) / 100


def _close(a: Decimal | None, b: Decimal | None, tol: Decimal = Decimal("1.00")) -> bool:
    return a is not None and b is not None and abs(a - b) <= tol


def find_duplicates(new: InvoiceRef, history: list[InvoiceRef]) -> list[DuplicateMatch]:
    matches = []
    for h in history:
        if h.id == new.id or not same_vendor(new, h):
            continue
        num = number_match(new.invoice_number, h.invoice_number)
        amount = _close(new.grand_total, h.grand_total)
        same_day = new.invoice_date is not None and new.invoice_date == h.invoice_date
        reasons = ["same vendor"]
        if num >= 0.8:
            reasons.append("same invoice number")
        if amount:
            reasons.append("same total")
        if same_day:
            reasons.append("same date")
        score = round(0.5 * num + 0.3 * amount + 0.2 * same_day, 3)
        if num >= 0.8 and (amount or same_day):
            matches.append(DuplicateMatch(h.id, score, reasons, "duplicate"))
        elif amount and same_day:
            # number unreadable or different, but same vendor, amount and day: ask a human
            matches.append(DuplicateMatch(h.id, score, reasons, "possible_duplicate"))
    return sorted(matches, key=lambda m: -m.score)


class TextEmbedder:
    """Sentence-embedding similarity of the OCR text (all-MiniLM-L6-v2). Optional signal."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True, batch_size=32).tolist()


def cosine(a: list[float], b: list[float]) -> float:
    return float(sum(x * y for x, y in zip(a, b, strict=True)))
